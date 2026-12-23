#!/usr/bin/env python3
"""Run 5 Generative AI & GAN-family models on health.db:
1. TimeGAN (14-day synthetic physiological sequences)
2. Conditional Diffusion (CSDI-style 5-day probabilistic recovery/RHR/HRV forecast)
3. Counterfactual VAE-GAN (latent physiological editing for Dec 6 -> Green recovery)
4. WGAN-GP (2025+ tabular run synthesis + critic anomaly scoring)
5. RealNVP Normalizing Flow (exact log-likelihood density & physiological anomaly detection)
"""

import json
import os
import sqlite3
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

torch.manual_seed(42)
np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


# ==============================================================================
# 1. TimeGAN (Time-Series Generative Adversarial Network)
# ==============================================================================
def run_timegan(df: pd.DataFrame) -> dict:
    cols = ["day_strain", "sleep_hrs", "deep_min", "hrv_rmssd_ms", "rhr_bpm", "recovery_score"]
    sub = df[cols].ffill(limit=2).dropna().reset_index(drop=True)
    scaler = MinMaxScaler()
    X_norm = scaler.fit_transform(sub.values).astype(np.float32)

    seq_len = 14
    seqs = np.array([X_norm[i : i + seq_len] for i in range(len(X_norm) - seq_len + 1)], dtype=np.float32)
    n_seq, T, D = seqs.shape
    H = 24
    Z_dim = 16

    class GRUNet(nn.Module):
        def __init__(self, in_dim, out_dim, act=None):
            super().__init__()
            self.rnn = nn.GRU(in_dim, H, num_layers=2, batch_first=True)
            self.fc = nn.Linear(H, out_dim)
            self.act = act

        def forward(self, x):
            h, _ = self.rnn(x)
            out = self.fc(h)
            return self.act(out) if self.act is not None else out

    embedder = GRUNet(D, H, torch.sigmoid)
    recovery = GRUNet(H, D, torch.sigmoid)
    generator = GRUNet(Z_dim, H, torch.sigmoid)
    supervisor = GRUNet(H, H, torch.sigmoid)
    discriminator = GRUNet(H, 1, None)

    X_t = torch.tensor(seqs)
    batch_size = 64

    def get_batch():
        idx = torch.randint(0, n_seq, (batch_size,))
        return X_t[idx]

    # Phase 1: Autoencoder pretraining
    opt_ae = torch.optim.Adam(list(embedder.parameters()) + list(recovery.parameters()), lr=2e-3)
    for _ in range(180):
        xb = get_batch()
        hb = embedder(xb)
        x_tilde = recovery(hb)
        loss = F.mse_loss(x_tilde, xb)
        opt_ae.zero_grad(); loss.backward(); opt_ae.step()

    # Phase 2: Supervised temporal dynamics pretraining
    opt_sup = torch.optim.Adam(list(generator.parameters()) + list(supervisor.parameters()), lr=2e-3)
    for _ in range(180):
        xb = get_batch()
        with torch.no_grad():
            hb = embedder(xb)
        h_sup = supervisor(hb[:, :-1, :])
        loss_s = F.mse_loss(h_sup, hb[:, 1:, :])
        opt_sup.zero_grad(); loss_s.backward(); opt_sup.step()

    # Phase 3: Joint Adversarial + Supervised + Moment-Matching training
    opt_g = torch.optim.Adam(list(generator.parameters()) + list(supervisor.parameters()), lr=1e-3)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=1e-3)
    opt_e = torch.optim.Adam(list(embedder.parameters()) + list(recovery.parameters()), lr=1e-3)

    for _ in range(220):
        for _ in range(2):
            xb = get_batch()
            zb = torch.randn(batch_size, T, Z_dim)
            hb = embedder(xb)
            h_hat = supervisor(generator(zb))
            x_hat = recovery(h_hat)

            y_real = discriminator(hb)
            y_fake = discriminator(h_hat)
            loss_u = F.binary_cross_entropy_with_logits(y_fake, torch.ones_like(y_fake))
            loss_s = F.mse_loss(supervisor(hb[:, :-1, :]), hb[:, 1:, :])
            loss_v = (
                torch.mean(torch.abs(x_hat.mean(dim=(0, 1)) - xb.mean(dim=(0, 1))))
                + torch.mean(torch.abs(x_hat.std(dim=(0, 1)) - xb.std(dim=(0, 1))))
            )
            loss_g = loss_u + 10.0 * torch.sqrt(loss_s + 1e-6) + 10.0 * loss_v
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()

            # Refine embedder/recovery
            hb2 = embedder(xb)
            x_tilde2 = recovery(hb2)
            loss_e = 10.0 * F.mse_loss(x_tilde2, xb) + 0.1 * F.mse_loss(supervisor(hb2[:, :-1, :]), hb2[:, 1:, :])
            opt_e.zero_grad(); loss_e.backward(); opt_e.step()

        xb = get_batch()
        zb = torch.randn(batch_size, T, Z_dim)
        with torch.no_grad():
            hb = embedder(xb)
            h_hat = supervisor(generator(zb))
        d_loss = (
            F.binary_cross_entropy_with_logits(discriminator(hb), torch.ones(batch_size, T, 1))
            + F.binary_cross_entropy_with_logits(discriminator(h_hat), torch.zeros(batch_size, T, 1))
        )
        opt_d.zero_grad(); d_loss.backward(); opt_d.step()

    # Generate 500 synthetic 14-day sequences
    with torch.no_grad():
        z_syn = torch.randn(500, T, Z_dim)
        x_syn_norm = recovery(supervisor(generator(z_syn))).numpy()

    real_orig = scaler.inverse_transform(seqs.reshape(-1, D)).reshape(n_seq, T, D)
    syn_orig = scaler.inverse_transform(x_syn_norm.reshape(-1, D)).reshape(500, T, D)

    # Metrics: Lag-1 autocorrelation & cross-correlation error
    def lag1_acf(arr):
        a = arr[:, :-1, :].reshape(-1, D)
        b = arr[:, 1:, :].reshape(-1, D)
        return [round(float(np.corrcoef(a[:, j], b[:, j])[0, 1]), 3) for j in range(D)]

    acf_real = lag1_acf(real_orig)
    acf_syn = lag1_acf(syn_orig)
    corr_real = np.corrcoef(real_orig.reshape(-1, D).T)
    corr_syn = np.corrcoef(syn_orig.reshape(-1, D).T)
    corr_frob = float(np.linalg.norm(corr_real - corr_syn) / D)

    # Post-hoc discriminative score (|0.5 - AUC| on flattened sequence stats)
    def feat(arr):
        return np.hstack([arr.mean(axis=1), arr.std(axis=1), arr[:, -1, :] - arr[:, 0, :]])

    idx_r = np.random.choice(n_seq, 400, replace=False)
    Xf = np.vstack([feat(real_orig[idx_r]), feat(syn_orig[:400])])
    yf = np.array([1] * 400 + [0] * 400)
    perm = np.random.permutation(len(yf))
    Xf, yf = Xf[perm], yf[perm]
    clf = LogisticRegression(max_iter=1000).fit(Xf[:600], yf[:600])
    disc_auc = float(roc_auc_score(yf[600:], clf.predict_proba(Xf[600:])[:, 1]))

    return {
        "n_real_14d_seqs": int(n_seq),
        "n_syn_14d_seqs": 500,
        "cols": cols,
        "lag1_acf_real": dict(zip(cols, acf_real)),
        "lag1_acf_syn": dict(zip(cols, acf_syn)),
        "cross_corr_frob_err": round(corr_frob, 3),
        "discriminative_score": round(abs(disc_auc - 0.5), 3),
        "syn_sample_traj": syn_orig[:5],
        "real_sample_traj": real_orig[-5:],
    }


# ==============================================================================
# 2. Conditional Diffusion (CSDI-style DDPM for 5-day Probabilistic Forecast)
# ==============================================================================
def run_conditional_diffusion(df: pd.DataFrame) -> dict:
    hist_cols = ["day_strain", "sleep_hrs", "deep_min", "hrv_rmssd_ms", "rhr_bpm", "recovery_score"]
    tgt_cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms"]
    sub = df[["date"] + hist_cols].ffill(limit=2).dropna().reset_index(drop=True)

    L_hist, H_fut = 7, 5
    sc_hist = StandardScaler()
    sc_tgt = StandardScaler()
    sc_str = StandardScaler()

    H_norm = sc_hist.fit_transform(sub[hist_cols].values).astype(np.float32)
    T_norm = sc_tgt.fit_transform(sub[tgt_cols].values).astype(np.float32)
    S_norm = sc_str.fit_transform(sub[["day_strain"]].values).astype(np.float32)

    conds, tgts = [], []
    for i in range(L_hist, len(sub) - H_fut + 1):
        c = np.concatenate([H_norm[i - L_hist : i].flatten(), S_norm[i : i + H_fut].flatten()])
        y = T_norm[i : i + H_fut].flatten()  # 5 * 3 = 15
        conds.append(c)
        tgts.append(y)
    conds = np.array(conds, dtype=np.float32)
    tgts = np.array(tgts, dtype=np.float32)

    split = int(0.8 * len(conds))
    C_tr, Y_tr = torch.tensor(conds[:split]), torch.tensor(tgts[:split])
    C_te, Y_te = torch.tensor(conds[split:]), tgts[split:]

    T_diff = 50
    betas = torch.linspace(1e-4, 0.08, T_diff)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)

    y_dim = Y_tr.shape[1]
    c_dim = C_tr.shape[1]

    class CondDenoiser(nn.Module):
        def __init__(self):
            super().__init__()
            self.t_emb = nn.Embedding(T_diff, 16)
            self.net = nn.Sequential(
                nn.Linear(y_dim + c_dim + 16, 128),
                nn.SiLU(),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, y_dim),
            )

        def forward(self, x_t, t, cond):
            return self.net(torch.cat([x_t, cond, self.t_emb(t)], dim=-1))

    model = CondDenoiser()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(500):
        idx = torch.randint(0, len(Y_tr), (64,))
        y0, cb = Y_tr[idx], C_tr[idx]
        t = torch.randint(0, T_diff, (64,))
        eps = torch.randn_like(y0)
        ab = alpha_bar[t].unsqueeze(-1)
        x_t = torch.sqrt(ab) * y0 + torch.sqrt(1.0 - ab) * eps
        loss = F.mse_loss(model(x_t, t, cb), eps)
        opt.zero_grad(); loss.backward(); opt.step()

    @torch.no_grad()
    def sample_ddpm(cond_batch, n_samples=50):
        B = cond_batch.shape[0]
        c_rep = cond_batch.unsqueeze(1).repeat(1, n_samples, 1).reshape(B * n_samples, -1)
        x = torch.randn(B * n_samples, y_dim)
        for t_idx in reversed(range(T_diff)):
            t_vec = torch.full((B * n_samples,), t_idx, dtype=torch.long)
            eps_hat = model(x, t_vec, c_rep)
            a, ab, b = alphas[t_idx], alpha_bar[t_idx], betas[t_idx]
            mean = (1.0 / torch.sqrt(a)) * (x - ((1.0 - a) / torch.sqrt(1.0 - ab)) * eps_hat)
            x = mean + (torch.sqrt(b) * torch.randn_like(x) if t_idx > 0 else 0.0)
        return x.reshape(B, n_samples, H_fut, len(tgt_cols)).numpy()

    samples_norm = sample_ddpm(C_te, n_samples=50)
    samples_orig = sc_tgt.inverse_transform(samples_norm.reshape(-1, len(tgt_cols))).reshape(len(Y_te), 50, H_fut, len(tgt_cols))
    y_te_orig = sc_tgt.inverse_transform(Y_te.reshape(-1, len(tgt_cols))).reshape(len(Y_te), H_fut, len(tgt_cols))

    p10 = np.percentile(samples_orig, 10, axis=1)
    p50 = np.percentile(samples_orig, 50, axis=1)
    p90 = np.percentile(samples_orig, 90, axis=1)

    metrics = {}
    for j, col in enumerate(tgt_cols):
        mae = float(mean_absolute_error(y_te_orig[:, :, j].ravel(), p50[:, :, j].ravel()))
        cov = float(np.mean((y_te_orig[:, :, j] >= p10[:, :, j]) & (y_te_orig[:, :, j] <= p90[:, :, j])))
        # Empirical CRPS: E|X - y| - 0.5 E|X - X'|
        s_j = samples_orig[:, :, :, j]  # (B, S, H)
        y_j = y_te_orig[:, None, :, j]
        term1 = np.mean(np.abs(s_j - y_j), axis=1)
        term2 = 0.5 * np.mean(np.abs(s_j[:, :25, :] - s_j[:, 25:, :]), axis=1)
        crps = float(np.mean(term1 - term2))
        metrics[col] = {"median_mae": round(mae, 2), "p10_p90_cov_pct": round(cov * 100, 1), "crps": round(crps, 2)}

    # Generate Dec 6 forecast fan under Moderate (strain=10) vs Heavy (strain=17) 5-day block
    last_hist = H_norm[-L_hist:].flatten()
    mod_strain = sc_str.transform(np.full((H_fut, 1), 10.0)).flatten()
    hvy_strain = sc_str.transform(np.full((H_fut, 1), 17.0)).flatten()
    c_mod = torch.tensor(np.concatenate([last_hist, mod_strain]), dtype=torch.float32).unsqueeze(0)
    c_hvy = torch.tensor(np.concatenate([last_hist, hvy_strain]), dtype=torch.float32).unsqueeze(0)
    fan_mod = sc_tgt.inverse_transform(sample_ddpm(c_mod, 100).reshape(-1, 3)).reshape(100, H_fut, 3)
    fan_hvy = sc_tgt.inverse_transform(sample_ddpm(c_hvy, 100).reshape(-1, 3)).reshape(100, H_fut, 3)

    return {
        "n_windows": int(len(conds)),
        "test_windows": int(len(Y_te)),
        "metrics_5d": metrics,
        "dec6_mod10_day1_to_5_median_rec": [round(float(x), 1) for x in np.median(fan_mod[:, :, 0], axis=0)],
        "dec6_hvy17_day1_to_5_median_rec": [round(float(x), 1) for x in np.median(fan_hvy[:, :, 0], axis=0)],
        "fan_mod": fan_mod,
        "fan_hvy": fan_hvy,
    }


# ==============================================================================
# 3. Counterfactual VAE-GAN (Latent Physiological Editing)
# ==============================================================================
def run_counterfactual_vaegan(df: pd.DataFrame) -> dict:
    f_cols = ["day_strain", "sleep_hrs", "deep_min", "hrv_rmssd_ms", "rhr_bpm", "restorative_sleep_pct"]
    sub = df[["date"] + f_cols + ["recovery_score"]].ffill(limit=2).dropna().reset_index(drop=True)
    sc_x = StandardScaler()
    X = sc_x.fit_transform(sub[f_cols].values).astype(np.float32)
    y = sub["recovery_score"].values.astype(np.float32)

    D, Z = len(f_cols), 8

    class VAEGAN(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(D, 32), nn.LeakyReLU(0.2), nn.Linear(32, 2 * Z))
            self.dec = nn.Sequential(nn.Linear(Z, 32), nn.LeakyReLU(0.2), nn.Linear(32, 32), nn.LeakyReLU(0.2), nn.Linear(32, D))
            self.disc = nn.Sequential(nn.Linear(D, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1))
            self.pred = nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, 1))

        def encode(self, x):
            h = self.enc(x)
            return h[:, :Z], h[:, Z:]

        def forward(self, x):
            mu, lv = self.encode(x)
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
            return self.dec(z), mu, lv

    vg = VAEGAN()
    opt_g = torch.optim.Adam(list(vg.enc.parameters()) + list(vg.dec.parameters()), lr=2e-3)
    opt_d = torch.optim.Adam(vg.disc.parameters(), lr=2e-3)
    opt_p = torch.optim.Adam(vg.pred.parameters(), lr=3e-3)

    Xt, yt = torch.tensor(X), torch.tensor(y).unsqueeze(-1)
    for _ in range(300):
        idx = torch.randint(0, len(Xt), (64,))
        xb, yb = Xt[idx], yt[idx]
        # Predictor
        loss_p = F.mse_loss(vg.pred(xb), yb)
        opt_p.zero_grad(); loss_p.backward(); opt_p.step()

        # VAE + GAN generator
        x_rec, mu, lv = vg(xb)
        z_p = torch.randn(64, Z)
        x_gen = vg.dec(z_p)
        kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
        loss_adv = F.binary_cross_entropy_with_logits(vg.disc(x_gen), torch.ones(64, 1))
        loss_vg = F.mse_loss(x_rec, xb) + 0.05 * kl + 0.1 * loss_adv
        opt_g.zero_grad(); loss_vg.backward(); opt_g.step()

        # Discriminator
        d_loss = (
            F.binary_cross_entropy_with_logits(vg.disc(xb), torch.ones(64, 1))
            + F.binary_cross_entropy_with_logits(vg.disc(x_gen.detach()), torch.zeros(64, 1))
        )
        opt_d.zero_grad(); d_loss.backward(); opt_d.step()

    # Optimize counterfactual starting from Dec 6
    dec6_row = sub[sub["date"] == "2026-12-06"].iloc[-1]
    x_dec6 = torch.tensor(sc_x.transform(dec6_row[f_cols].values.reshape(1, -1)), dtype=torch.float32)
    with torch.no_grad():
        mu0, _ = vg.encode(x_dec6)
        pred_orig = float(vg.pred(x_dec6).item())

    z_cf = mu0.clone().detach().requires_grad_(True)
    opt_cf = torch.optim.Adam([z_cf], lr=0.04)
    for _ in range(250):
        x_cf = vg.dec(z_cf)
        y_hat = vg.pred(x_cf)
        d_score = vg.disc(x_cf)
        loss_cf = (
            F.relu(78.0 - y_hat).pow(2).mean()
            + 1.5 * F.mse_loss(x_cf, x_dec6)
            + 0.5 * F.relu(-d_score).mean()
        )
        opt_cf.zero_grad(); loss_cf.backward(); opt_cf.step()

    with torch.no_grad():
        x_cf_orig = sc_x.inverse_transform(vg.dec(z_cf).numpy())[0]
        pred_cf = float(vg.pred(vg.dec(z_cf)).item())

    orig_vals = {col: round(float(dec6_row[col]), 2) for col in f_cols}
    cf_vals = {col: round(float(x_cf_orig[j]), 2) for j, col in enumerate(f_cols)}
    deltas = {col: round(cf_vals[col] - orig_vals[col], 2) for col in f_cols}

    return {
        "n_days": int(len(sub)),
        "dec6_actual_recovery": round(float(dec6_row["recovery_score"]), 1),
        "dec6_pred_recovery": round(pred_orig, 1),
        "counterfactual_pred_recovery": round(pred_cf, 1),
        "original_dec6": orig_vals,
        "counterfactual_green": cf_vals,
        "minimal_deltas": deltas,
    }


# ==============================================================================
# 4. WGAN-GP for 2025+ Tabular Runs + Critic Anomaly Scoring
# ==============================================================================
def run_wgan_gp(df: pd.DataFrame, conn: sqlite3.Connection) -> dict:
    runs = pd.read_sql_query("""
        SELECT date, distance_km*0.621371 AS distance_mi, avg_pace_min_per_mi AS pace,
               avg_hr, avg_cadence_spm AS cadence_spm, elevation_gain_m AS elev_gain_m
        FROM activities
        WHERE source='garmin' AND activity_type='running' AND date >= '2025-01-01'
          AND avg_pace_min_per_mi BETWEEN 6.5 AND 13.0 AND avg_hr BETWEEN 125 AND 185
        ORDER BY date
    """, conn).merge(df[["date", "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs"]], on="date", how="left")

    cols = ["pace", "distance_mi", "avg_hr", "cadence_spm", "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs"]
    sub = runs[["date"] + cols].dropna().reset_index(drop=True)
    sc = StandardScaler()
    X = sc.fit_transform(sub[cols].values).astype(np.float32)
    Xt = torch.tensor(X)
    D, Z = len(cols), 16

    G = nn.Sequential(nn.Linear(Z, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, D))
    C = nn.Sequential(nn.Linear(D, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1))
    opt_g = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.9))
    opt_c = torch.optim.Adam(C.parameters(), lr=1e-3, betas=(0.5, 0.9))

    B = 32
    for _ in range(350):
        for _ in range(5):
            idx = torch.randint(0, len(Xt), (B,))
            real = Xt[idx]
            fake = G(torch.randn(B, Z)).detach()
            eps = torch.rand(B, 1)
            interp = (eps * real + (1 - eps) * fake).requires_grad_(True)
            c_int = C(interp)
            grads = torch.autograd.grad(c_int.sum(), interp, create_graph=True)[0]
            gp = ((grads.norm(2, dim=1) - 1.0) ** 2).mean()
            c_loss = C(fake).mean() - C(real).mean() + 10.0 * gp
            opt_c.zero_grad(); c_loss.backward(); opt_c.step()

        g_loss = -C(G(torch.randn(B, Z))).mean()
        opt_g.zero_grad(); g_loss.backward(); opt_g.step()

    with torch.no_grad():
        syn_norm = G(torch.randn(500, Z)).numpy()
        critic_scores = C(Xt).squeeze(-1).numpy()

    syn_orig = sc.inverse_transform(syn_norm)
    real_orig = sub[cols].values

    w_dists = [round(float(wasserstein_distance(X[:, j], syn_norm[:, j])), 3) for j in range(D)]
    ks_pass = sum(1 for j in range(D) if ks_2samp(real_orig[:, j], syn_orig[:, j]).pvalue > 0.05)

    sub["critic_score"] = critic_scores
    outliers = sub.nsmallest(5, "critic_score")[["date", "pace", "distance_mi", "avg_hr", "recovery_score", "critic_score"]]

    return {
        "n_real_runs": int(len(sub)),
        "n_syn_runs": 500,
        "mean_std_wasserstein_dist": round(float(np.mean(w_dists)), 3),
        "ks_pass_count": f"{ks_pass}/{D}",
        "top_5_anomalous_runs": [
            {
                "date": r["date"],
                "pace": round(float(r["pace"]), 2),
                "dist_mi": round(float(r["distance_mi"]), 2),
                "avg_hr": int(round(r["avg_hr"])),
                "recovery": round(float(r["recovery_score"]), 1),
                "critic_score": round(float(r["critic_score"]), 2),
            }
            for _, r in outliers.iterrows()
        ],
        "real_pace_hr": real_orig[:, [0, 2]],
        "syn_pace_hr": syn_orig[:, [0, 2]],
    }


# ==============================================================================
# 5. RealNVP Normalizing Flow (Exact Log-Likelihood Density & Anomaly Detection)
# ==============================================================================
def run_realnvp(df: pd.DataFrame) -> dict:
    cols = ["day_strain", "sleep_hrs", "deep_min", "hrv_rmssd_ms", "rhr_bpm", "recovery_score"]
    sub = df[["date"] + cols].ffill(limit=2).dropna().reset_index(drop=True)
    sc = StandardScaler()
    X = sc.fit_transform(sub[cols].values).astype(np.float32)
    D = len(cols)

    class AffineCoupling(nn.Module):
        def __init__(self, mask):
            super().__init__()
            self.register_buffer("mask", mask)
            self.s_net = nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, D), nn.Tanh())
            self.t_net = nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, D))

        def forward(self, x):
            x_m = x * self.mask
            s = self.s_net(x_m) * (1.0 - self.mask) * 0.8
            t = self.t_net(x_m) * (1.0 - self.mask)
            z = x_m + (1.0 - self.mask) * (x * torch.exp(s) + t)
            log_det = s.sum(dim=-1)
            return z, log_det

    masks = [torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.float32),
             torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.float32)] * 2
    layers = nn.ModuleList([AffineCoupling(m) for m in masks])

    def log_prob(x):
        z = x
        ld_sum = torch.zeros(x.shape[0])
        for layer in layers:
            z, ld = layer(z)
            ld_sum = ld_sum + ld
        log_pz = -0.5 * (z.pow(2) + np.log(2.0 * np.pi)).sum(dim=-1)
        return log_pz + ld_sum

    split = int(0.8 * len(X))
    X_tr, X_te = torch.tensor(X[:split]), torch.tensor(X[split:])
    opt = torch.optim.Adam(layers.parameters(), lr=2e-3)
    for _ in range(450):
        idx = torch.randint(0, len(X_tr), (64,))
        loss = -log_prob(X_tr[idx]).mean()
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        te_nll_per_dim = float((-log_prob(X_te).mean() / D).item())
        all_ll = log_prob(torch.tensor(X)).numpy()

    sub["log_prob"] = all_ll
    dec6 = sub[sub["date"] == "2026-12-06"].iloc[-1]
    dec6_pct = float(np.mean(all_ll <= dec6["log_prob"]) * 100.0)
    anom = sub.nsmallest(5, "log_prob")

    return {
        "n_days": int(len(sub)),
        "test_nll_nats_per_dim": round(te_nll_per_dim, 3),
        "dec6_log_prob": round(float(dec6["log_prob"]), 2),
        "dec6_density_percentile": round(dec6_pct, 1),
        "top_5_anomalous_days": [
            {
                "date": r["date"],
                "log_prob": round(float(r["log_prob"]), 2),
                "rhr": round(float(r["rhr_bpm"]), 1),
                "hrv": round(float(r["hrv_rmssd_ms"]), 1),
                "recovery": round(float(r["recovery_score"]), 1),
                "strain": round(float(r["day_strain"]), 1),
            }
            for _, r in anom.iterrows()
        ],
        "all_log_probs": all_ll,
    }


def make_charts(tg, cd, cf, wg, nf):
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})

    # Chart 1: TimeGAN Lag-1 ACF + Conditional Diffusion 5d Forecast Fan
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    cols = tg["cols"]
    x = np.arange(len(cols))
    w = 0.35
    ax1.bar(x - w / 2, [tg["lag1_acf_real"][c] for c in cols], w, label="Real", color="#0f172a")
    ax1.bar(x + w / 2, [tg["lag1_acf_syn"][c] for c in cols], w, label="TimeGAN Synthetic", color="#3b82f6")
    ax1.set_xticks(x); ax1.set_xticklabels([c.replace("_", "\n") for c in cols], fontsize=7.5)
    ax1.set_title("TimeGAN: Real vs Synthetic Lag-1 Autocorrelation", fontweight="bold")
    ax1.set_ylabel("Lag-1 ACF"); ax1.legend(fontsize=8)

    days = np.arange(1, 6)
    fm = cd["fan_mod"][:, :, 0]
    fh = cd["fan_hvy"][:, :, 0]
    ax2.fill_between(days, np.percentile(fm, 10, axis=0), np.percentile(fm, 90, axis=0), color="#10b981", alpha=0.22, label="Moderate Strain (10) P10-P90")
    ax2.plot(days, np.median(fm, axis=0), "-o", color="#059669", linewidth=2, label="Moderate Median")
    ax2.fill_between(days, np.percentile(fh, 10, axis=0), np.percentile(fh, 90, axis=0), color="#ef4444", alpha=0.18, label="Heavy Strain (17) P10-P90")
    ax2.plot(days, np.median(fh, axis=0), "--s", color="#dc2626", linewidth=2, label="Heavy Median")
    ax2.set_title("Conditional Diffusion: 5-Day Recovery Fan (from Dec 6)", fontweight="bold")
    ax2.set_xlabel("Forecast Horizon (Days Ahead)"); ax2.set_ylabel("Recovery Score (%)")
    ax2.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "genai_timegan_diffusion.png"), dpi=150)
    plt.close(fig)

    # Chart 2: Counterfactual VAE-GAN + WGAN-GP Pace/HR + RealNVP Log-Prob
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.0))
    cf_cols = list(cf["minimal_deltas"].keys())
    deltas = [cf["minimal_deltas"][c] for c in cf_cols]
    colors = ["#10b981" if d >= 0 else "#ef4444" for d in deltas]
    ax1.barh(range(len(cf_cols)), deltas, color=colors, alpha=0.85)
    ax1.set_yticks(range(len(cf_cols))); ax1.set_yticklabels(cf_cols, fontsize=8)
    ax1.axvline(0, color="#334155", linewidth=1)
    ax1.set_title(f"Counterfactual VAE-GAN\nDec 6 ({cf['dec6_pred_recovery']}%) -> Green ({cf['counterfactual_pred_recovery']}%)", fontweight="bold", fontsize=9)
    ax1.set_xlabel("Minimal Delta (Raw Units)")

    rp, sp = wg["real_pace_hr"], wg["syn_pace_hr"]
    ax2.scatter(rp[:, 0], rp[:, 1], s=18, alpha=0.65, color="#0f172a", label="Real Runs")
    ax2.scatter(sp[:, 0], sp[:, 1], s=14, alpha=0.35, color="#3b82f6", label="WGAN-GP Syn")
    ax2.set_title("WGAN-GP: 2025+ Runs (Pace vs Avg HR)", fontweight="bold", fontsize=9)
    ax2.set_xlabel("Pace (min/mi)"); ax2.set_ylabel("Avg HR (bpm)")
    ax2.legend(fontsize=7.5)

    ll = nf["all_log_probs"]
    ax3.hist(ll, bins=40, color="#6366f1", alpha=0.75, edgecolor="#ffffff")
    ax3.axvline(nf["dec6_log_prob"], color="#f59e0b", linewidth=2, linestyle="--", label=f"Dec 6 ({nf['dec6_density_percentile']}th pct)")
    ax3.axvline(np.percentile(ll, 1), color="#dc2626", linewidth=1.8, linestyle=":", label="1st Pct Anomaly")
    ax3.set_title("RealNVP Flow: Exact Log-Likelihood", fontweight="bold", fontsize=9)
    ax3.set_xlabel("log p(x)"); ax3.set_ylabel("Days")
    ax3.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "genai_cf_wgan_flow.png"), dpi=150)
    plt.close(fig)


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)

    tg = run_timegan(df)
    cd = run_conditional_diffusion(df)
    cf = run_counterfactual_vaegan(df)
    wg = run_wgan_gp(df, conn)
    nf = run_realnvp(df)
    make_charts(tg, cd, cf, wg, nf)
    conn.close()

    out = {
        "1_TimeGAN": {k: v for k, v in tg.items() if "traj" not in k},
        "2_Conditional_Diffusion": {k: v for k, v in cd.items() if not k.startswith("fan_")},
        "3_Counterfactual_VAE_GAN": cf,
        "4_WGAN_GP": {k: v for k, v in wg.items() if "pace_hr" not in k},
        "5_RealNVP_Flow": {k: v for k, v in nf.items() if k != "all_log_probs"},
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
