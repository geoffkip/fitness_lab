#!/usr/bin/env python3
"""
WHOOP Journal Deep-Dive (Parts 3, 4, 5):
  Part 3: 2-Day Lagged ("Hangover") Effects (Day t+1 vs Day t+2)
  Part 4: Habit Bundles & Behavioral Archetype Clustering
  Part 5: Cross-Validation Against Objective Sensors (Pixel Watch, Garmin, WHOOP HR) & Nutrition Logs
"""

import os
import sqlite3
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)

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


def load_data():
    conn = sqlite3.connect(DB_PATH)
    j = pd.read_sql("SELECT date, question, answered_yes FROM whoop_journal", conn)
    dw = pd.read_sql("SELECT * FROM daily_whoop ORDER BY date", conn)
    dg = pd.read_sql("SELECT date, steps, pixel_rhr, pixel_hrv_ms, pixel_resp_rate, pixel_skin_temp_c, pixel_temp_dev_c FROM daily_google ORDER BY date", conn)
    gar = pd.read_sql("SELECT date, steps AS gar_steps, rhr_bpm AS gar_rhr, body_battery_high, body_battery_low, stress_avg, hrv_ms AS gar_hrv FROM daily_garmin ORDER BY date", conn)
    nut = pd.read_sql("""
        SELECT date,
               COUNT(*) AS n_meals,
               SUM(calories) AS calories,
               SUM(protein_g) AS protein_g,
               SUM(carbs_g) AS carbs_g,
               SUM(fat_g) AS fat_g,
               SUM(fiber_g) AS fiber_g,
               SUM(sugar_g) AS sugar_g,
               SUM(sodium_mg) AS sodium_mg,
               SUM(COALESCE(is_after_8pm, 0)) AS late_meals
        FROM nutrition_logs
        GROUP BY date
    """, conn)
    act = pd.read_sql("""
        SELECT date,
               COUNT(*) AS n_workouts,
               SUM(duration_min) AS workout_min,
               SUM(CASE WHEN LOWER(activity_type) LIKE '%run%' THEN duration_min ELSE 0 END) AS run_min
        FROM activities
        GROUP BY date
    """, conn)
    conn.close()

    # Filter to active journal days (yes_cnt > 0) to avoid unlogged default-0 days
    day_yes = j.groupby("date")["answered_yes"].sum()
    active_dates = set(day_yes[day_yes > 0].index)
    j_active = j[j["date"].isin(active_dates)].copy()

    # Pivot active journal to wide (date x question)
    j_wide = j_active.pivot_table(index="date", columns="question", values="answered_yes", aggfunc="max")

    # Full calendar index for clean t+1 and t+2 shifts
    all_dates = pd.date_range("2022-10-17", "2026-12-12", freq="D").strftime("%Y-%m-%d")
    base = pd.DataFrame({"date": all_dates})
    base = base.merge(dw, on="date", how="left")
    base = base.merge(dg, on="date", how="left")
    base = base.merge(gar, on="date", how="left")
    base = base.merge(nut, on="date", how="left")
    base = base.merge(act, on="date", how="left")
    base = base.sort_values("date").reset_index(drop=True)

    return j_active, j_wide, base, active_dates


# ==============================================================================
# PART 3: 2-Day Lagged ("Hangover") Effects (Day t+1 vs Day t+2)
# ==============================================================================
def run_part3(j_wide, base):
    print("\n" + "=" * 80)
    print("PART 3: 2-DAY LAGGED ('HANGOVER') EFFECTS (Day t+1 vs Day t+2)")
    print("=" * 80)

    # Candidate questions: >= 20 Yes days and <= 95% Yes rate on active days
    q_stats = []
    for col in j_wide.columns:
        s = j_wide[col].dropna()
        n = len(s)
        yes = int(s.sum())
        pct = yes / n if n > 0 else 0
        if n >= 200 and yes >= 20 and pct <= 0.95:
            q_stats.append((col, n, yes, pct))
    q_df = pd.DataFrame(q_stats, columns=["question", "n", "yes", "pct"])

    outcomes = [
        ("recovery_score", "Recovery (%)"),
        ("hrv_rmssd_ms", "WHOOP HRV (ms)"),
        ("rhr_bpm", "WHOOP RHR (bpm)"),
        ("pixel_temp_dev_c", "Pixel Temp Dev (°C)"),
        ("pixel_hrv_ms", "Pixel HRV (ms)"),
    ]

    # Build shifted outcomes on calendar-aligned base
    shifted = base[["date", "recovery_score", "hrv_rmssd_ms", "rhr_bpm", "day_strain", "pixel_temp_dev_c", "pixel_hrv_ms"]].copy()
    for col, _ in outcomes:
        shifted[f"{col}_t1"] = shifted[col].shift(-1)
        shifted[f"{col}_t2"] = shifted[col].shift(-2)

    merged = j_wide.reset_index().merge(shifted, on="date", how="inner")

    results = []
    for _, row in q_df.iterrows():
        q = row["question"]
        for out_col, out_label in outcomes:
            for lag, lag_col in [(1, f"{out_col}_t1"), (2, f"{out_col}_t2")]:
                sub = merged[[q, lag_col, out_col, "day_strain"]].dropna()
                if len(sub) < 80 or sub[q].sum() < 15:
                    continue
                X = sm.add_constant(sub[[q, out_col, "day_strain"]])
                y = sub[lag_col]
                try:
                    mod = sm.OLS(y, X).fit(cov_type="HC3")
                    coef = mod.params[q]
                    se = mod.bse[q]
                    pval = mod.pvalues[q]
                    results.append({
                        "question": q,
                        "yes_days": int(sub[q].sum()),
                        "n": len(sub),
                        "outcome": out_col,
                        "outcome_label": out_label,
                        "lag": lag,
                        "beta": coef,
                        "se": se,
                        "p": pval,
                    })
                except Exception:
                    pass

    res_df = pd.DataFrame(results)

    # Pivot lag 1 vs lag 2 for Recovery, HRV, RHR, Pixel Temp Dev
    rec = res_df[res_df["outcome"] == "recovery_score"].pivot(index="question", columns="lag", values=["beta", "p"])
    rec.columns = ["rec_b1", "rec_b2", "rec_p1", "rec_p2"]
    hrv = res_df[res_df["outcome"] == "hrv_rmssd_ms"].pivot(index="question", columns="lag", values=["beta", "p"])
    hrv.columns = ["hrv_b1", "hrv_b2", "hrv_p1", "hrv_p2"]
    rhr = res_df[res_df["outcome"] == "rhr_bpm"].pivot(index="question", columns="lag", values=["beta", "p"])
    rhr.columns = ["rhr_b1", "rhr_b2", "rhr_p1", "rhr_p2"]
    tmp = res_df[res_df["outcome"] == "pixel_temp_dev_c"].pivot(index="question", columns="lag", values=["beta", "p"])
    tmp.columns = ["tmp_b1", "tmp_b2", "tmp_p1", "tmp_p2"]

    summary = rec.join(hrv, how="outer").join(rhr, how="outer").join(tmp, how="outer").reset_index()
    summary = summary.merge(q_df[["question", "yes"]], on="question", how="left")

    # Significant Day +2 effects (p < 0.05) across any outcome
    sig_t2 = res_df[(res_df["lag"] == 2) & (res_df["p"] < 0.05)].sort_values("p")
    print("\nTop Significant Day +2 ('Hangover' / Delayed) Effects (p < 0.05, HC3 OLS):")
    print(sig_t2[["question", "outcome_label", "yes_days", "beta", "se", "p"]].head(25).to_string(index=False))

    print("\nDay +1 vs Day +2 Comparison for Key Behaviors (Recovery % & HRV ms & RHR bpm):")
    key_qs = [
        "Have any alcoholic drinks?",
        "Feeling sick or ill?",
        "Experienced jet lag?",
        "Traveled on a plane?",
        "Ate food close to bedtime?",
        "Experienced stress?",
        "Worked late?",
        "Viewed a screen device in bed?",
        "Consumed added sugar?",
        "Did Zone 2 cardio?",
        "Took a vacation day?",
        "Received massage therapy?",
        "Saw direct sunlight upon waking up?",
    ]
    sub_sum = summary[summary["question"].isin(key_qs)].copy()
    print(sub_sum[["question", "yes", "rec_b1", "rec_p1", "rec_b2", "rec_p2", "hrv_b1", "hrv_b2", "rhr_b1", "rhr_b2"]].round(3).to_string(index=False))

    return res_df, summary


# ==============================================================================
# PART 4: Habit Bundles & Co-Occurrence Clustering
# ==============================================================================
def run_part4(j_wide, base):
    print("\n" + "=" * 80)
    print("PART 4: HABIT BUNDLES & BEHAVIORAL ARCHETYPE CLUSTERING")
    print("=" * 80)

    # Select well-populated, non-trivial questions (answered >= 650 active days, 5% <= yes <= 95%)
    cols = []
    for c in j_wide.columns:
        s = j_wide[c].dropna()
        if len(s) >= 650:
            pct = s.mean()
            if 0.05 <= pct <= 0.95:
                cols.append(c)
    print(f"Clustering on {len(cols)} habits across {len(j_wide)} active journal days.")

    # Impute missing with column mean (for days where a specific question wasn't in the prompt)
    X_raw = j_wide[cols].copy()
    X_imp = X_raw.apply(lambda s: s.fillna(s.mean()), axis=0)

    # 1. Strongest habit co-occurrences (Pearson/Phi correlation)
    corr = X_raw.corr()
    pairs = []
    for i in range(len(cols)):
        for k in range(i + 1, len(cols)):
            r = corr.iloc[i, k]
            if not np.isnan(r):
                pairs.append((cols[i], cols[k], r))
    pairs_df = pd.DataFrame(pairs, columns=["habit_1", "habit_2", "r"]).sort_values("r", ascending=False)
    print("\nTop 10 Positive Habit Co-Occurrences:")
    print(pairs_df.head(10).to_string(index=False))
    print("\nTop 8 Negative Habit Trade-Offs:")
    print(pairs_df.tail(8).to_string(index=False))

    # 2. K-Means clustering on standardized habit matrix
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    best_k, best_sil = 4, -1
    sil_scores = {}
    for k in [3, 4, 5, 6]:
        km = KMeans(n_clusters=k, n_init=25, random_state=42)
        lbl = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, lbl)
        sil_scores[k] = sil
        if sil > best_sil:
            best_sil = sil
            best_k = k
    print(f"\nSilhouette scores by k: { {k: round(v, 4) for k, v in sil_scores.items()} } -> choosing k={best_k}")

    km = KMeans(n_clusters=best_k, n_init=30, random_state=42)
    clusters = km.fit_predict(X_scaled)

    j_clust = X_imp.copy()
    j_clust["cluster"] = clusters
    j_clust = j_clust.reset_index()

    # Characterize each cluster by top over-represented habits vs overall mean
    overall_mean = X_imp.mean()
    cluster_names = {}
    print("\nBehavioral Archetype Signatures (top distinguishing habits vs overall mean):")
    for c in range(best_k):
        sub = j_clust[j_clust["cluster"] == c][cols]
        diff = (sub.mean() - overall_mean).sort_values(ascending=False)
        top_pos = [(q.replace("?", ""), round(sub[q].mean()*100, 1), round(diff[q]*100, 1)) for q in diff.head(4).index]
        top_neg = [(q.replace("?", ""), round(sub[q].mean()*100, 1), round(diff[q]*100, 1)) for q in diff.tail(2).index]
        print(f"  Cluster {c} (n={len(sub)} days):")
        print(f"    + Over-indexed: {top_pos}")
        print(f"    - Under-indexed: {top_neg}")
        # Create readable short label from top 2 distinguishing habits
        h1 = diff.index[0].replace("?", "")
        h2 = diff.index[1].replace("?", "")
        cluster_names[c] = f"C{c}: {h1[:22]} + {h2[:22]}"

    # Compare next-day (t+1) outcomes across clusters
    shifted = base[["date", "recovery_score", "hrv_rmssd_ms", "rhr_bpm", "deep_min", "rem_min", "sleep_efficiency_pct", "day_strain", "pixel_hrv_ms", "pixel_temp_dev_c"]].copy()
    for col in ["recovery_score", "hrv_rmssd_ms", "rhr_bpm", "deep_min", "rem_min", "sleep_efficiency_pct", "pixel_hrv_ms", "pixel_temp_dev_c"]:
        shifted[f"{col}_t1"] = shifted[col].shift(-1)

    m = j_clust[["date", "cluster"]].merge(shifted, on="date", how="inner")
    m["cluster_name"] = m["cluster"].map(cluster_names)

    out_cols = ["recovery_score_t1", "hrv_rmssd_ms_t1", "rhr_bpm_t1", "deep_min_t1", "rem_min_t1", "sleep_efficiency_pct_t1", "pixel_hrv_ms_t1"]
    agg = m.groupby("cluster")[out_cols].agg(["count", "mean"])
    print("\nNext-Day (t+1) Physiological Outcomes by Behavioral Archetype:")
    mean_tbl = m.groupby("cluster")[out_cols].mean().round(2)
    mean_tbl["n_days"] = m.groupby("cluster").size()
    print(mean_tbl.to_string())

    # Kruskal-Wallis / ANOVA across clusters
    print("\nAcross-Cluster Statistical Tests (Kruskal-Wallis):")
    for oc in out_cols:
        groups = [g[oc].dropna().values for _, g in m.groupby("cluster")]
        groups = [g for g in groups if len(g) > 5]
        if len(groups) >= 2:
            stat, p = stats.kruskal(*groups)
            print(f"  {oc:26s}: H={stat:.2f}, p={p:.4g}")

    return j_clust, m, pairs_df, corr, cols, cluster_names


# ==============================================================================
# PART 5: Cross-Validation Against Objective Sensors & Nutrition Logs
# ==============================================================================
def run_part5(j_wide, base):
    print("\n" + "=" * 80)
    print("PART 5: CROSS-VALIDATION AGAINST OBJECTIVE SENSORS & NUTRITION LOGS")
    print("=" * 80)

    df = j_wide.reset_index().merge(base, on="date", how="inner")

    validations = []

    def test_binary(q_col, target_col, label, target_label):
        if q_col not in df.columns or target_col not in df.columns:
            return
        sub = df[[q_col, target_col]].dropna()
        g1 = sub[sub[q_col] == 1][target_col]
        g0 = sub[sub[q_col] == 0][target_col]
        if len(g1) < 5 or len(g0) < 5:
            return
        t_stat, p_val = stats.mannwhitneyu(g1, g0, alternative="two-sided")
        diff = g1.mean() - g0.mean()
        validations.append({
            "journal_q": label,
            "objective_metric": target_label,
            "n_yes": len(g1),
            "n_no": len(g0),
            "mean_yes": g1.mean(),
            "mean_no": g0.mean(),
            "diff": diff,
            "p_mwu": p_val,
        })

    # 1. Nutrition cross-validation (n~82 active days with nutrition_logs)
    test_binary("Consumed added sugar?", "sugar_g", "Consumed added sugar?", "Logged Sugar (g/day)")
    test_binary("Consumed added sugar?", "carbs_g", "Consumed added sugar?", "Logged Carbs (g/day)")
    test_binary("Consumed added sugar?", "calories", "Consumed added sugar?", "Logged Calories (kcal)")
    test_binary("Avoided processed foods?", "sodium_mg", "Avoided processed foods?", "Logged Sodium (mg/day)")
    test_binary("Avoided processed foods?", "fiber_g", "Avoided processed foods?", "Logged Fiber (g/day)")
    test_binary("Avoided processed foods?", "sugar_g", "Avoided processed foods?", "Logged Sugar (g/day)")
    test_binary("Snacked in between meals?", "n_meals", "Snacked in between meals?", "Logged Meals/Entries (#)")
    test_binary("Ate food close to bedtime?", "late_meals", "Ate food close to bedtime?", "Meals After 8pm (#)")

    # 2. Stress & Work vs Objective HR / Garmin Stress / Pixel Watch
    test_binary("Experienced stress?", "stress_avg", "Experienced stress?", "Garmin Stress Avg")
    test_binary("Experienced stress?", "body_battery_low", "Experienced stress?", "Garmin Body Battery Low")
    test_binary("Experienced stress?", "avg_hr_bpm", "Experienced stress?", "WHOOP Day Avg HR (bpm)")
    test_binary("Experienced stress?", "max_hr_bpm", "Experienced stress?", "WHOOP Day Max HR (bpm)")
    test_binary("Experienced stress?", "pixel_rhr", "Experienced stress?", "Pixel RHR (bpm)")
    test_binary("Experienced stress?", "pixel_hrv_ms", "Experienced stress?", "Pixel HRV (ms)")
    test_binary("Worked late?", "avg_hr_bpm", "Worked late?", "WHOOP Day Avg HR (bpm)")
    test_binary("Worked late?", "pixel_rhr", "Worked late?", "Pixel RHR (bpm)")
    test_binary("Spent time on work video calls?", "stress_avg", "Work video calls?", "Garmin Stress Avg")
    test_binary("Spent time on work video calls?", "avg_hr_bpm", "Work video calls?", "WHOOP Day Avg HR (bpm)")

    # 3. Zone 2 Cardio & Outdoors vs Objective Strain / Steps / Workout Min
    test_binary("Did Zone 2 cardio?", "day_strain", "Did Zone 2 cardio?", "WHOOP Day Strain")
    test_binary("Did Zone 2 cardio?", "workout_min", "Did Zone 2 cardio?", "Logged Workout Min")
    test_binary("Did Zone 2 cardio?", "steps", "Did Zone 2 cardio?", "Google/Pixel Steps")
    test_binary("Spend time outdoors?", "steps", "Spend time outdoors?", "Google/Pixel Steps")

    # 4. Illness vs Objective Temp / Resp Rate / SpO2
    test_binary("Feeling sick or ill?", "pixel_temp_dev_c", "Feeling sick or ill?", "Pixel Temp Dev (°C)")
    test_binary("Feeling sick or ill?", "skin_temp_c", "Feeling sick or ill?", "WHOOP Skin Temp (°C)")
    test_binary("Feeling sick or ill?", "respiratory_rate", "Feeling sick or ill?", "WHOOP Resp Rate (brpm)")
    test_binary("Feeling sick or ill?", "rhr_bpm", "Feeling sick or ill?", "WHOOP RHR (bpm)")
    test_binary("Feeling sick or ill?", "hrv_rmssd_ms", "Feeling sick or ill?", "WHOOP HRV (ms)")

    val_df = pd.DataFrame(validations)
    print("\nJournal vs. Objective Sensor & Nutrition Validation Results:")
    print(val_df.round(3).to_string(index=False))
    return val_df


# ==============================================================================
# PLOTTING
# ==============================================================================
def make_plots(res_df, m_clust, cluster_names, val_df):
    # Plot 1: Part 3 (Day +1 vs Day +2 Lagged Effects) & Part 4 (Cluster Outcomes)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    # Left: Day +1 vs Day +2 Recovery Beta for key habits
    key_qs = [
        "Feeling sick or ill?",
        "Have any alcoholic drinks?",
        "Experienced jet lag?",
        "Traveled on a plane?",
        "Ate food close to bedtime?",
        "Experienced stress?",
        "Worked late?",
        "Viewed a screen device in bed?",
        "Did Zone 2 cardio?",
        "Received massage therapy?",
        "Saw direct sunlight upon waking up?",
        "Took a vacation day?",
    ]
    sub = res_df[(res_df["outcome"] == "recovery_score") & (res_df["question"].isin(key_qs))].copy()
    piv = sub.pivot(index="question", columns="lag", values="beta").dropna()
    piv = piv.reindex([q for q in key_qs if q in piv.index])
    y_pos = np.arange(len(piv))
    h = 0.36
    axes[0].barh(y_pos + h/2, piv[1], height=h, color="#38bdf8", label="Day +1 (Next Morning)")
    axes[0].barh(y_pos - h/2, piv[2], height=h, color="#f472b6", label="Day +2 (2-Day Lag / Hangover)")
    axes[0].axvline(0, color="#64748b", linestyle="--", linewidth=1)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([q.replace("?", "") for q in piv.index], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Adjusted Effect on WHOOP Recovery (%) [HC3 OLS]")
    axes[0].set_title("Part 3: Immediate (Day +1) vs. 2-Day Lagged (Day +2) Recovery Impact", fontweight="bold")
    axes[0].legend(loc="lower right", frameon=True, facecolor="#1e293b", edgecolor="#334155")
    axes[0].grid(axis="x", alpha=0.3)

    # Right: Part 4 Behavioral Archetype Next-Day Recovery & HRV
    c_agg = m_clust.groupby("cluster").agg(
        rec=("recovery_score_t1", "mean"),
        hrv=("hrv_rmssd_ms_t1", "mean"),
        n=("recovery_score_t1", "count")
    ).reset_index()
    x_pos = np.arange(len(c_agg))
    bars = axes[1].bar(x_pos, c_agg["rec"], color=["#22d3ee", "#a78bfa", "#34d399", "#fbbf24", "#f87171", "#60a5fa"][:len(c_agg)], width=0.55)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f"Cluster {c}\n(n={n})" for c, n in zip(c_agg["cluster"], c_agg["n"])], fontsize=9)
    axes[1].set_ylabel("Mean Next-Day WHOOP Recovery (%)")
    axes[1].set_ylim(0, max(c_agg["rec"]) * 1.22)
    axes[1].set_title("Part 4: Next-Day Recovery by Behavioral Archetype", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    for b, (_, row) in zip(bars, c_agg.iterrows()):
        axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 1.2,
                     f"{row['rec']:.1f}%\n(HRV {row['hrv']:.0f}ms)",
                     ha="center", va="bottom", fontsize=8.5, color="#f8fafc")

    plt.tight_layout()
    p1 = os.path.join(ART_DIR, "journal_lag2_and_bundles.png")
    plt.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close()

    # Plot 2: Part 5 Cross-Validation (Objective Sensor & Nutrition Checks)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [
        ("Consumed added sugar?", "Logged Sugar (g/day)", "Journal Sugar Tag vs. Logged Sugar (g)", axes[0, 0], "#f472b6"),
        ("Did Zone 2 cardio?", "WHOOP Day Strain", "Journal Zone 2 Tag vs. WHOOP Strain", axes[0, 1], "#34d399"),
        ("Feeling sick or ill?", "Pixel Temp Dev (°C)", "Journal Illness Tag vs. Pixel Temp Dev (°C)", axes[1, 0], "#fbbf24"),
        ("Experienced stress?", "WHOOP Day Avg HR (bpm)", "Journal Stress Tag vs. WHOOP Avg HR (bpm)", axes[1, 1], "#38bdf8"),
    ]
    for jq, om, title, ax, col in panels:
        r = val_df[(val_df["journal_q"] == jq) & (val_df["objective_metric"] == om)]
        if len(r) == 1:
            r = r.iloc[0]
            vals = [r["mean_no"], r["mean_yes"]]
            bars = ax.bar(["Journal = No\n(n={})".format(int(r["n_no"])), "Journal = Yes\n(n={})".format(int(r["n_yes"]))],
                          vals, color=["#475569", col], width=0.5)
            ax.set_title(f"{title}\n(diff={r['diff']:+.2f}, p={r['p_mwu']:.3g})", fontsize=10, fontweight="bold")
            ax.grid(axis="y", alpha=0.3)
            ymin = min(vals) * 0.85 if min(vals) > 0 else min(vals) * 1.25
            ymax = max(vals) * 1.18 if max(vals) > 0 else max(abs(min(vals))*0.3, 0.1)
            if min(vals) < 0 and max(vals) > 0:
                ymin, ymax = min(vals) * 1.3, max(vals) * 1.3
            ax.set_ylim(ymin, ymax)
            for b, v in zip(bars, vals):
                offset = abs(ymax - ymin) * 0.03
                y_txt = v + offset if v >= 0 else v - offset * 2.2
                ax.text(b.get_x() + b.get_width()/2, y_txt, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    p2 = os.path.join(ART_DIR, "journal_sensor_crossval.png")
    plt.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plots:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    j_active, j_wide, base, active_dates = load_data()
    res_df, summary_p3 = run_part3(j_wide, base)
    j_clust, m_clust, pairs_df, corr, cols, cluster_names = run_part4(j_wide, base)
    val_df = run_part5(j_wide, base)
    make_plots(res_df, m_clust, cluster_names, val_df)
