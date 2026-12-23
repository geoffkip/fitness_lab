import json, math, os, sqlite3, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import KFold

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

DB = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)

def norm_cdf(x, mu, sd):
    return 0.5 * (1.0 + math.erf((x - mu) / (sd * math.sqrt(2.0))))

def bayesian_dml_posterior(W, T, Y, is_binary_t=True, prior_sd=10.0, scale=1.0, thresh=0.0):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    yh, th = np.zeros(len(Y)), np.zeros(len(T))
    for tr, te in kf.split(W):
        yh[te] = xgb.XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.04, subsample=0.8, reg_lambda=2.0, random_state=42, n_jobs=-1).fit(W.iloc[tr], Y.iloc[tr]).predict(W.iloc[te])
        if is_binary_t:
            th[te] = xgb.XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.04, subsample=0.8, reg_lambda=2.0, eval_metric="logloss", random_state=42, n_jobs=-1).fit(W.iloc[tr], T.iloc[tr]).predict_proba(W.iloc[te])[:, 1]
        else:
            th[te] = xgb.XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.04, subsample=0.8, reg_lambda=2.0, random_state=42, n_jobs=-1).fit(W.iloc[tr], T.iloc[tr]).predict(W.iloc[te])

    yr = Y.values - yh
    tr = (T.values - th) / scale
    # Normal-Normal conjugate update with empirical noise variance (and weakly informative N(0, prior_sd^2))
    n = len(yr)
    sxx = float(np.sum(tr ** 2))
    sxy = float(np.sum(tr * yr))
    ols_b = sxy / max(1e-12, sxx)
    sigma2 = float(np.sum((yr - ols_b * tr) ** 2) / max(1, n - 1))

    post_var = 1.0 / (sxx / sigma2 + 1.0 / (prior_sd ** 2))
    post_mean = post_var * (sxy / sigma2)
    post_sd = math.sqrt(post_var)

    hdi_lo = post_mean - 1.96 * post_sd
    hdi_hi = post_mean + 1.96 * post_sd
    p_gt_0 = 1.0 - norm_cdf(0.0, post_mean, post_sd)
    p_gt_thresh = 1.0 - norm_cdf(thresh, post_mean, post_sd)
    return {
        "n": int(n),
        "post_mean": round(post_mean, 3),
        "post_sd": round(post_sd, 3),
        "hdi_95": [round(hdi_lo, 3), round(hdi_hi, 3)],
        "p_gt_0": round(p_gt_0 * 100, 1),
        "p_lt_0": round((1.0 - p_gt_0) * 100, 1),
        "thresh": thresh,
        "p_gt_thresh": round(p_gt_thresh * 100, 1),
    }

conn = sqlite3.connect(DB)
df = load_daily_panel(conn)

d = df.copy()
d["next_rec"] = d["recovery_score"].shift(-1)
d["next_hrv"] = d["hrv_rmssd_ms"].shift(-1)
d["next_rhr"] = d["rhr_bpm"].shift(-1)
d["ran"] = (d["run_min"] > 0).astype(int)
d["lifted"] = (d["strength_min"] > 0).astype(int)
d["high_strain"] = (d["day_strain"] >= 14.0).astype(int)
d["high_sod"] = (d["sodium_mg"] > 3000).astype(float)

W_cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "strain_7d_avg", "run_min_7d", "weight_ffill", "steps"]

tests = []

sub = d.dropna(subset=["next_rec", "next_hrv", "next_rhr", "recovery_score"])
tests.append(("Running Day → Next RHR (bpm)", bayesian_dml_posterior(sub[W_cols], sub["ran"], sub["next_rhr"], True, thresh=1.0)))
tests.append(("Running Day → Next Recovery (%)", bayesian_dml_posterior(sub[W_cols], sub["ran"], sub["next_rec"], True, thresh=-2.0)))
tests.append(("Strength Day → Next Recovery (%)", bayesian_dml_posterior(sub[W_cols], sub["lifted"], sub["next_rec"], True, thresh=1.0)))
tests.append(("High Strain (≥14) → Next RHR (bpm)", bayesian_dml_posterior(sub[W_cols], sub["high_strain"], sub["next_rhr"], True, thresh=0.5)))

# +1h sleep -> Next HRV
sub_s = d.dropna(subset=["sleep_hrs", "hrv_rmssd_ms", "day_strain", "rhr_bpm", "run_min_7d"]).copy()
sub_s["prev_strain"] = d["day_strain"].shift(1).reindex(sub_s.index)
sub_s["prev_rhr"] = d["rhr_bpm"].shift(1).reindex(sub_s.index)
sub_s["prev_hrv"] = d["hrv_rmssd_ms"].shift(1).reindex(sub_s.index)
sub_s = sub_s.dropna(subset=["prev_strain", "prev_rhr", "prev_hrv"])
tests.append(("+1 hr Sleep → Next HRV (ms)", bayesian_dml_posterior(sub_s[["prev_strain", "prev_rhr", "prev_hrv", "run_min_7d"]], sub_s["sleep_hrs"], sub_s["hrv_rmssd_ms"], False, thresh=1.0)))

# Sodium & Late meals
sub_n = sub.dropna(subset=["sodium_mg", "after_8pm"])
tests.append(("High Sodium (>3g) → Next RHR (bpm)", bayesian_dml_posterior(sub_n[W_cols], sub_n["high_sod"].astype(int), sub_n["next_rhr"], True, thresh=0.5)))
tests.append(("After-8pm Meal → Next RHR (bpm)", bayesian_dml_posterior(sub_n[W_cols], sub_n["after_8pm"].astype(int), sub_n["next_rhr"], True, thresh=0.5)))

# Plot posterior distributions for RHR effects (4 panels) & Recovery/HRV effects
rhr_tests = [t for t in tests if "RHR" in t[0]]
other_tests = [t for t in tests if "RHR" not in t[0]]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
colors = ["#dc2626", "#f97316", "#7c3aed", "#64748b"]
for idx, (lbl, res) in enumerate(rhr_tests):
    mu, sd = res["post_mean"], res["post_sd"]
    xs = np.linspace(mu - 3.5*sd, mu + 3.5*sd, 200)
    ys = (1.0 / (sd * np.sqrt(2*np.pi))) * np.exp(-0.5 * ((xs - mu)/sd)**2)
    ax1.plot(xs, ys, color=colors[idx], linewidth=2, label=f"{lbl.split(' →')[0]}: {mu:+.2f} bpm (P>0: {res['p_gt_0']}%)")
    ax1.fill_between(xs, ys, color=colors[idx], alpha=0.18)
ax1.axvline(0, color="#0f172a", linestyle="--", linewidth=1.2)
ax1.set_title("Bayesian Posterior Effects on Next-Morning RHR (bpm)", fontweight="bold")
ax1.set_xlabel("Causal Effect on RHR (bpm)")
ax1.set_ylabel("Posterior Density")
ax1.legend(fontsize=8)

c2 = ["#2563eb", "#16a34a", "#0d9488"]
for idx, (lbl, res) in enumerate(other_tests):
    mu, sd = res["post_mean"], res["post_sd"]
    xs = np.linspace(mu - 3.5*sd, mu + 3.5*sd, 200)
    ys = (1.0 / (sd * np.sqrt(2*np.pi))) * np.exp(-0.5 * ((xs - mu)/sd)**2)
    ax2.plot(xs, ys, color=c2[idx], linewidth=2, label=f"{lbl}: {mu:+.2f} (P>0: {res['p_gt_0']}%)")
    ax2.fill_between(xs, ys, color=c2[idx], alpha=0.18)
ax2.axvline(0, color="#0f172a", linestyle="--", linewidth=1.2)
ax2.set_title("Bayesian Posterior Effects on Recovery % & HRV (ms)", fontweight="bold")
ax2.set_xlabel("Causal Effect (Recovery % or HRV ms)")
ax2.legend(fontsize=8)

fig.tight_layout()
fig.savefig(os.path.join(ART_DIR, "bayesian_posteriors.png"), dpi=150)
plt.close(fig)

print(json.dumps({lbl: res for lbl, res in tests}, indent=2))
