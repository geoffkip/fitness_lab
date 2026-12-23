#!/usr/bin/env python3
"""Benchmark Vanilla RNN, GRU, and Delta-LSTM on stationary 14d deltas + LSTM Autoencoder for 7d sequence anomalies."""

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
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

torch.manual_seed(42)
np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


class SeqClassifier(nn.Module):
    def __init__(self, rnn_type: str, in_dim: int, hid: int = 16):
        super().__init__()
        if rnn_type == "RNN":
            self.rnn = nn.RNN(in_dim, hid, batch_first=True)
        elif rnn_type == "GRU":
            self.rnn = nn.GRU(in_dim, hid, batch_first=True)
        else:
            self.rnn = nn.LSTM(in_dim, hid, batch_first=True)
        self.drop = nn.Dropout(0.25)
        self.fc = nn.Linear(hid, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)


def train_eval_seq(X_tr, y_tr, X_te, y_te, rnn_type: str):
    model = SeqClassifier(rnn_type, X_tr.shape[2], hid=16)
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(1.0, y_tr.sum())], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=2e-3)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)

    # Early stopping on last 15% of train
    val_n = max(20, int(0.15 * len(X_tr)))
    best_loss, best_state, wait = 1e9, None, 0
    for _ in range(120):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(X_tr_t[:-val_n]), y_tr_t[:-val_n])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            v_loss = float(loss_fn(model(X_tr_t[-val_n:]), y_tr_t[-val_n:]))
        if v_loss < best_loss - 1e-4:
            best_loss = v_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 15:
                break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_te_t)).numpy()

    return {
        "roc_auc": round(float(roc_auc_score(y_te, probs)), 3),
        "pr_auc": round(float(average_precision_score(y_te, probs)), 3),
        "acc": round(float(accuracy_score(y_te, (probs >= 0.5).astype(int))), 3),
        "probs": probs,
    }


class LSTMAutoencoder(nn.Module):
    def __init__(self, in_dim: int, hid: int = 12):
        super().__init__()
        self.enc = nn.LSTM(in_dim, hid, batch_first=True)
        self.dec = nn.LSTM(hid, in_dim, batch_first=True)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        rep = h.squeeze(0).unsqueeze(1).repeat(1, x.size(1), 1)
        recon, _ = self.dec(rep)
        return recon


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)
    conn.close()

    df["hrv_30d_med"] = df["hrv_rmssd_ms"].rolling(30, min_periods=10).median().shift(1)
    df["hrv_vs_med"] = df["hrv_rmssd_ms"] - df["hrv_30d_med"]
    df["next_yr"] = (df["recovery_score"].shift(-1) < 67).astype(float)
    df["next_rhr_spike"] = (df["rhr_vs_med"].shift(-1) >= 2.0).astype(float)

    f_cols = ["rhr_vs_med", "hrv_vs_med", "day_strain", "sleep_hrs", "restorative_sleep_pct", "run_min", "strength_min"]
    sub = df[["date"] + f_cols + ["next_yr", "next_rhr_spike"]].ffill(limit=2).dropna().reset_index(drop=True)

    seq_len = 14
    X_sc = StandardScaler().fit_transform(sub[f_cols].values)
    Xs, y_yr, y_spk, dates = [], [], [], []
    for i in range(seq_len, len(sub)):
        Xs.append(X_sc[i - seq_len : i])
        y_yr.append(sub["next_yr"].iloc[i - 1])
        y_spk.append(sub["next_rhr_spike"].iloc[i - 1])
        dates.append(sub["date"].iloc[i])
    Xs = np.array(Xs, dtype=np.float32)
    y_yr = np.array(y_yr, dtype=np.float32)
    y_spk = np.array(y_spk, dtype=np.float32)

    split = int(0.8 * len(Xs))
    res_tasks = {"TaskA_YellowRed_NextDay": {}, "TaskB_RHR_Spike_2bpm": {}}
    for arch in ("RNN", "GRU", "LSTM"):
        rA = train_eval_seq(Xs[:split], y_yr[:split], Xs[split:], y_yr[split:], arch)
        rB = train_eval_seq(Xs[:split], y_spk[:split], Xs[split:], y_spk[split:], arch)
        rA.pop("probs"); rB.pop("probs")
        res_tasks["TaskA_YellowRed_NextDay"][arch] = rA
        res_tasks["TaskB_RHR_Spike_2bpm"][arch] = rB

    # LSTM Autoencoder on 7-day sequences of [rhr_vs_med, hrv_vs_med, sleep_hrs, day_strain]
    ae_cols = ["rhr_vs_med", "hrv_vs_med", "sleep_hrs", "day_strain"]
    sub_ae = df[["date"] + ae_cols].ffill(limit=2).dropna().reset_index(drop=True)
    X_ae_sc = StandardScaler().fit_transform(sub_ae[ae_cols].values)
    Xs_ae, d_ae = [], []
    for i in range(7, len(sub_ae)):
        Xs_ae.append(X_ae_sc[i - 7 : i])
        d_ae.append(sub_ae["date"].iloc[i - 1])
    Xs_ae = torch.tensor(np.array(Xs_ae, dtype=np.float32))
    ae = LSTMAutoencoder(len(ae_cols), hid=12)
    opt = torch.optim.Adam(ae.parameters(), lr=0.015)
    for _ in range(90):
        opt.zero_grad()
        loss = nn.MSELoss()(ae(Xs_ae), Xs_ae)
        loss.backward()
        opt.step()

    ae.eval()
    with torch.no_grad():
        recon = ae(Xs_ae)
        errs = ((recon - Xs_ae) ** 2).mean(dim=(1, 2)).numpy()

    ae_df = pd.DataFrame({"date": d_ae, "recon_mse": errs})
    top5_ae = ae_df.sort_values("recon_mse", ascending=False).head(5).round(3).to_dict(orient="records")
    dec6_ae = ae_df[ae_df["date"] >= "2026-12-04"].round(3).to_dict(orient="records")

    # Chart
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    archs = ["RNN", "GRU", "LSTM"]
    x = np.arange(3)
    aucs_a = [res_tasks["TaskA_YellowRed_NextDay"][a]["roc_auc"] for a in archs]
    aucs_b = [res_tasks["TaskB_RHR_Spike_2bpm"][a]["roc_auc"] for a in archs]
    ax1.bar(x - 0.18, aucs_a, width=0.35, color="#2563eb", label="Next-Day Yellow/Red (<67%)")
    ax1.bar(x + 0.18, aucs_b, width=0.35, color="#dc2626", label="Next-Day RHR Spike (≥+2 bpm)")
    ax1.axhline(0.5, color="#475569", linestyle=":", linewidth=1)
    ax1.set_xticks(x); ax1.set_xticklabels(archs)
    ax1.set_ylim(0.4, 0.85)
    ax1.set_ylabel("Test ROC-AUC")
    ax1.set_title("Stationary 14d Sequence Benchmark: RNN vs GRU vs LSTM", fontweight="bold")
    ax1.legend(fontsize=8)

    ae_26 = ae_df[ae_df["date"] >= "2026-01-01"]
    ax2.plot(pd.to_datetime(ae_26["date"]), ae_26["recon_mse"], color="#7c3aed", linewidth=1.4)
    thresh = float(np.quantile(errs, 0.97))
    ax2.axhline(thresh, color="#dc2626", linestyle="--", linewidth=1.2, label="97th Pct Anomaly Threshold")
    ax2.set_title("2026 LSTM Autoencoder: 7-Day Trajectory Anomaly Score", fontweight="bold")
    ax2.set_ylabel("Reconstruction MSE")
    ax2.legend(fontsize=8)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "rnn_lstm_benchmark.png"), dpi=150)
    plt.close(fig)

    print(json.dumps({
        "n_sequences": int(len(Xs)),
        "pos_rate_yr_test": round(float(y_yr[split:].mean()), 3),
        "pos_rate_spike_test": round(float(y_spk[split:].mean()), 3),
        "classifiers": res_tasks,
        "lstm_autoencoder_top5": top5_ae,
        "lstm_autoencoder_dec4_6": dec6_ae,
    }, indent=2))


if __name__ == "__main__":
    main()
