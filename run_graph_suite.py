#!/usr/bin/env python3
"""
Advanced Graph Suite: Dynamic Graphs, Graphical Lasso, Node2Vec & Meal Graph Transformer
========================================================================================
1. Dynamic Graph Topology: Winter (Jan-Feb 2026) vs Peak (Aug-Sep 2026) vs Recent (Nov-Dec 2026)
2. Graphical Lasso (Sparse Partial-Correlation Skeleton) + MST & Betweenness Centrality
3. Node2Vec-Style Random-Walk Embeddings (Biased walks + PPMI-SVD on Meal-Ingredient Graph)
4. Lightweight PyTorch Meal-Ingredient Graph Transformer (Multi-Head Self-Attention + [CLS])
   predicting meal calories, protein_g, and sodium_mg vs Ridge baseline (chronological 80/20)
"""

import os
import re
import sqlite3
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import networkx as nx
from collections import Counter, defaultdict

from sklearn.preprocessing import StandardScaler
from sklearn.covariance import GraphicalLassoCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)

np.random.seed(42)
torch.manual_seed(42)

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#161922",
    "axes.edgecolor": "#2d3343",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#232838",
    "font.size": 9.2,
})

STOPWORDS = {
    "the", "and", "with", "for", "from", "that", "this", "into", "over", "some",
    "cup", "cups", "oz", "gram", "grams", "tbsp", "tsp", "slice", "slices", "piece",
    "pieces", "bowl", "plate", "serving", "meal", "analysis", "consisting", "containing",
    "balanced", "homemade", "cooked", "fresh", "large", "small", "medium", "side", "dish",
    "style", "light", "heavy", "added", "extra", "roasted", "grilled", "baked", "fried",
    "steamed", "sliced", "chopped", "diced", "mixed", "plain", "half", "whole", "two",
    "one", "three", "approx", "about", "calories", "kcal", "estimated", "total", "protein",
    "carbs", "fat", "fiber", "sugar", "sodium", "nutrition", "breakfast", "lunch", "dinner",
    "snack", "table", "wooden", "white", "black", "red", "green", "brown", "sweet", "sour",
}


def tokenize_meal(text):
    if not isinstance(text, str):
        return []
    words = re.findall(r"[a-z]{3,}", text.lower())
    return [w for w in words if w not in STOPWORDS]


def load_whoop_google():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    w = pd.read_sql(
        "SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms, respiratory_rate, "
        "day_strain, sleep_duration_min, deep_min, rem_min FROM daily_whoop ORDER BY date",
        conn,
    )
    g = pd.read_sql("SELECT date, steps FROM daily_google", conn)
    conn.close()
    df = w.merge(g, on="date", how="left")
    df["sleep_hrs"] = df["sleep_duration_min"] / 60.0
    return df


def load_meals():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    m = pd.read_sql(
        "SELECT date, meal_name, calories, protein_g, carbs_g, fat_g, sodium_mg "
        "FROM nutrition_logs WHERE meal_name IS NOT NULL AND calories > 0 "
        "ORDER BY date, id",
        conn,
    )
    conn.close()
    return m


# ------------------------------------------------------------------------------
# 1. DYNAMIC GRAPH TOPOLOGY (ERA COMPARISON)
# ------------------------------------------------------------------------------
def run_1_dynamic_graphs(df):
    print("=" * 92)
    print("1. DYNAMIC GRAPH TOPOLOGY (2026 ERA COMPARISON — |Spearman r|)")
    print("=" * 92)
    cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "respiratory_rate",
            "day_strain", "sleep_hrs", "deep_min", "rem_min", "steps"]
    short = {
        "recovery_score": "Rec", "rhr_bpm": "RHR", "hrv_rmssd_ms": "HRV",
        "respiratory_rate": "Resp", "day_strain": "Strain", "sleep_hrs": "Sleep",
        "deep_min": "Deep", "rem_min": "REM", "steps": "Steps",
    }
    eras = {
        "Winter_2026 (Jan-Feb)": ("2026-01-01", "2026-02-28"),
        "Peak_2026 (Aug-Sep)":   ("2026-08-01", "2026-09-30"),
        "Recent_2026 (Nov-Dec)": ("2026-11-01", "2026-12-31"),
    }

    era_corrs = {}
    era_metrics = {}
    for name, (d0, d1) in eras.items():
        sub = df[(df["date"] >= d0) & (df["date"] <= d1)][cols].dropna()
        corr = sub.corr(method="spearman").fillna(0.0)
        era_corrs[name] = corr
        A = corr.abs().values.copy()
        np.fill_diagonal(A, 0.0)

        # Full weighted graph for spectral algebraic connectivity (Fiedler lambda_2)
        G_full = nx.Graph()
        for c in cols:
            G_full.add_node(short[c])
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                w = float(A[i, j])
                if w > 0:
                    G_full.add_edge(short[cols[i]], short[cols[j]], weight=w)
        L = nx.laplacian_matrix(G_full, weight="weight").toarray()
        evals = np.sort(np.linalg.eigvalsh(L))
        fiedler = float(evals[1])

        # Sparse graph (|r| >= 0.25) for density
        edges_sparse = [(short[cols[i]], short[cols[j]], float(corr.iloc[i, j]))
                        for i in range(len(cols)) for j in range(i + 1, len(cols))
                        if abs(corr.iloc[i, j]) >= 0.25]
        max_edges = len(cols) * (len(cols) - 1) // 2
        density = len(edges_sparse) / max_edges
        avg_strength = float(A.sum(axis=1).mean())
        edges_sparse.sort(key=lambda x: -abs(x[2]))

        era_metrics[name] = (len(sub), fiedler, density, avg_strength)
        print(f"  {name:22s} (n={len(sub):2d}) | Fiedler λ₂={fiedler:.3f} | "
              f"Density(|r|>=0.25)={density:.2f} ({len(edges_sparse)}/{max_edges}) | "
              f"Avg Strength={avg_strength:.2f}")
        top3 = ", ".join([f"{a}↔{b} ({r:+.2f})" for a, b, r in edges_sparse[:4]])
        print(f"    Top edges: {top3}")

    # Edge rewiring (mean |Δr| across all 36 pairs)
    print("\n  Pairwise Edge Rewiring (mean |Δr| across all 36 metric pairs):")
    names = list(eras.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            c1, c2 = era_corrs[names[i]].values, era_corrs[names[j]].values
            iu = np.triu_indices(len(cols), k=1)
            diff = np.abs(c1[iu] - c2[iu])
            top_idx = np.argmax(diff)
            pair = f"{short[cols[iu[0][top_idx]]]}↔{short[cols[iu[1][top_idx]]]}"
            print(f"    {names[i]} vs {names[j]}: mean |Δr| = {diff.mean():.3f} | "
                  f"biggest shift: {pair} ({c1[iu][top_idx]:+.2f} → {c2[iu][top_idx]:+.2f})")

    return era_corrs, era_metrics, [short[c] for c in cols], cols


# ------------------------------------------------------------------------------
# 2. GRAPHICAL LASSO (SPARSE PARTIAL CORRELATIONS) + MST
# ------------------------------------------------------------------------------
def run_2_glasso_mst(df):
    print("\n" + "=" * 92)
    print("2. GRAPHICAL LASSO (DIRECT PARTIAL CORRELATIONS) + MST & BETWEENNESS")
    print("=" * 92)
    cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "respiratory_rate",
            "day_strain", "sleep_hrs", "deep_min", "rem_min"]
    short = {
        "recovery_score": "Rec", "rhr_bpm": "RHR", "hrv_rmssd_ms": "HRV",
        "respiratory_rate": "Resp", "day_strain": "Strain", "sleep_hrs": "Sleep",
        "deep_min": "Deep", "rem_min": "REM",
    }
    sub = df[cols].dropna().copy()
    X = StandardScaler().fit_transform(sub.values)
    gl = GraphicalLassoCV(cv=5, max_iter=500).fit(X)
    P = gl.precision_
    d = np.sqrt(np.diag(P))
    pcorr = -P / np.outer(d, d)
    np.fill_diagonal(pcorr, 0.0)

    n_pairs = len(cols) * (len(cols) - 1) // 2
    edges = []
    G = nx.Graph()
    for c in cols:
        G.add_node(short[c])
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(pcorr[i, j])
            if abs(val) > 1e-4:
                edges.append((short[cols[i]], short[cols[j]], val))
                G.add_edge(short[cols[i]], short[cols[j]], weight=abs(val), signed=val, dist=1.0 - min(abs(val), 0.99))

    edges.sort(key=lambda x: -abs(x[2]))
    sparsity = 1.0 - len(edges) / n_pairs
    print(f"  n={len(sub)} complete days | optimal alpha={gl.alpha_:.4f} | "
          f"active edges={len(edges)}/{n_pairs} (sparsity={sparsity*100:.1f}% zeroed)")
    print("  Top 8 direct partial-correlation edges:")
    for a, b, v in edges[:8]:
        print(f"    {a:6s} ↔ {b:6s} : partial r = {v:+.3f}")

    # MST on distance = 1 - |partial r|
    T = nx.minimum_spanning_tree(G, weight="dist")
    bc = nx.betweenness_centrality(T)
    print("\n  MST Backbone Edges (most direct physiological skeleton):")
    for u, v, d_attr in sorted(T.edges(data=True), key=lambda x: -x[2]["weight"]):
        print(f"    {u:6s} — {v:6s} (|partial r|={d_attr['weight']:.3f}, signed={d_attr['signed']:+.3f})")
    top_bc = sorted(bc.items(), key=lambda x: -x[1])[:4]
    print("  MST Betweenness Centrality (bridges):", ", ".join([f"{k}: {v:.2f}" for k, v in top_bc]))
    return pcorr, [short[c] for c in cols], T, edges


# ------------------------------------------------------------------------------
# 3. NODE2VEC-STYLE RANDOM-WALK EMBEDDINGS (MEAL-INGREDIENT CO-OCCURRENCE)
# ------------------------------------------------------------------------------
def run_3_node2vec(meals):
    print("\n" + "=" * 92)
    print("3. NODE2VEC-STYLE RANDOM-WALK EMBEDDINGS (INGREDIENT CO-OCCURRENCE GRAPH)")
    print("=" * 92)
    token_lists = [list(dict.fromkeys(tokenize_meal(t))) for t in meals["meal_name"]]
    counts = Counter(w for toks in token_lists for w in toks)
    vocab = [w for w, c in counts.most_common(120) if c >= 15]
    vset = set(vocab)

    G = nx.Graph()
    for w in vocab:
        G.add_node(w)
    for toks in token_lists:
        keep = [w for w in toks if w in vset]
        for i in range(len(keep)):
            for j in range(i + 1, len(keep)):
                u, v = keep[i], keep[j]
                if G.has_edge(u, v):
                    G[u][v]["weight"] += 1.0
                else:
                    G.add_edge(u, v, weight=1.0)

    # Filter out isolated nodes
    vocab = [w for w in vocab if G.degree(w) > 0]
    idx = {w: i for i, w in enumerate(vocab)}
    n_v = len(vocab)

    # Biased random walks (Node2Vec p=1.0, q=0.5)
    p_ret, q_io = 1.0, 0.5
    walks_per_node = 16
    walk_len = 12
    cooc = np.zeros((n_v, n_v), dtype=np.float64)

    for start in vocab:
        for _ in range(walks_per_node):
            walk = [start]
            while len(walk) < walk_len:
                cur = walk[-1]
                nbrs = list(G.neighbors(cur))
                if not nbrs:
                    break
                if len(walk) == 1:
                    ws = np.array([G[cur][nb]["weight"] for nb in nbrs], dtype=np.float64)
                else:
                    prev = walk[-2]
                    ws = []
                    for nb in nbrs:
                        base = G[cur][nb]["weight"]
                        if nb == prev:
                            ws.append(base / p_ret)
                        elif G.has_edge(prev, nb):
                            ws.append(base)
                        else:
                            ws.append(base / q_io)
                    ws = np.array(ws, dtype=np.float64)
                ws /= ws.sum()
                walk.append(np.random.choice(nbrs, p=ws))
            # Count co-occurrences in window ±2
            for i in range(len(walk)):
                wi = idx[walk[i]]
                for j in range(max(0, i - 2), min(len(walk), i + 3)):
                    if i != j:
                        cooc[wi, idx[walk[j]]] += 1.0

    # Shifted PPMI + SVD -> 16-dim Node2Vec embedding
    total = cooc.sum() + 1e-12
    row_sum = cooc.sum(axis=1, keepdims=True) + 1e-12
    col_sum = cooc.sum(axis=0, keepdims=True) + 1e-12
    pmi = np.log((cooc * total) / (row_sum * col_sum) + 1e-12)
    ppmi = np.maximum(pmi, 0.0)
    U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
    emb = U[:, :16] * np.sqrt(S[:16])
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)

    print(f"  Ingredient Graph: {n_v} nodes, {G.number_of_edges()} edges | "
          f"{n_v * walks_per_node} biased walks (p={p_ret}, q={q_io}, len={walk_len})")
    probes = ["chicken", "rice", "eggs", "yogurt", "pasta", "salmon", "avocado"]
    sim = emb @ emb.T
    for w in probes:
        if w not in idx:
            continue
        i = idx[w]
        order = np.argsort(-sim[i])
        nbrs = [(vocab[j], float(sim[i, j])) for j in order if j != i][:4]
        s_str = ", ".join([f"{nw} ({sv:.2f})" for nw, sv in nbrs])
        print(f"    {w:9s} → {s_str}")
    return vocab, emb, G


# ------------------------------------------------------------------------------
# 4. LIGHTWEIGHT PYTORCH MEAL–INGREDIENT GRAPH TRANSFORMER
# ------------------------------------------------------------------------------
class MealGraphTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=32, n_heads=4, dropout=0.25):
        super().__init__()
        self.embed = nn.Embedding(vocab_size + 1, d_model, padding_idx=0)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.05)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.head = nn.Linear(d_model, 3)  # calories, protein_g, sodium_mg (standardized)

    def forward(self, x, need_weights=False):
        B = x.size(0)
        tok_emb = self.embed(x)  # (B, L, D)
        cls = self.cls_tok.expand(B, -1, -1)
        h = torch.cat([cls, tok_emb], dim=1)  # (B, L+1, D)
        # Padding mask: True where ignored (CLS=False)
        pad_mask = torch.cat([
            torch.zeros((B, 1), dtype=torch.bool, device=x.device),
            (x == 0)
        ], dim=1)
        h_n = self.norm1(h)
        attn_out, attn_w = self.attn(
            h_n, h_n, h_n, key_padding_mask=pad_mask,
            need_weights=need_weights, average_attn_weights=True,
        )
        h = h + attn_out
        h = h + self.ffn(self.norm2(h))
        pred = self.head(h[:, 0, :])
        return pred, attn_w


def run_4_meal_graph_transformer(meals):
    print("\n" + "=" * 92)
    print("4. LIGHTWEIGHT MEAL–INGREDIENT GRAPH TRANSFORMER (vs RIDGE TF-IDF BASELINE)")
    print("=" * 92)
    m = meals.dropna(subset=["calories", "protein_g", "sodium_mg"]).copy()
    m = m[(m["calories"] >= 20) & (m["calories"] <= 2500) & (m["sodium_mg"] >= 0) & (m["sodium_mg"] <= 5000)].reset_index(drop=True)
    # Build token sequences
    tok_lists = [list(dict.fromkeys(tokenize_meal(t))) for t in m["meal_name"]]
    counts = Counter(w for toks in tok_lists for w in toks)
    vocab = [w for w, c in counts.most_common(300) if c >= 5]
    v2i = {w: i + 1 for i, w in enumerate(vocab)}  # 0 = PAD
    i2v = {i + 1: w for i, w in enumerate(vocab)}

    max_len = 12
    X_ids = np.zeros((len(m), max_len), dtype=np.int64)
    keep_mask = np.zeros(len(m), dtype=bool)
    for row_i, toks in enumerate(tok_lists):
        ids = [v2i[w] for w in toks if w in v2i][:max_len]
        if ids:
            X_ids[row_i, :len(ids)] = ids
            keep_mask[row_i] = True

    m = m[keep_mask].reset_index(drop=True)
    X_ids = X_ids[keep_mask]
    y_raw = m[["calories", "protein_g", "sodium_mg"]].values.astype(np.float32)

    # Strict chronological 80/20 split
    split = int(len(m) * 0.80)
    y_scaler = StandardScaler().fit(y_raw[:split])
    y_sc = y_scaler.transform(y_raw).astype(np.float32)

    print(f"  Usable meals: {len(m)} (train={split}, test={len(m)-split} chronological) | "
          f"vocab={len(vocab)} tokens | max_len={max_len}")

    # Ridge TF-IDF baseline
    vec = TfidfVectorizer(max_features=300, stop_words=list(STOPWORDS))
    X_tr_tf = vec.fit_transform(m["meal_name"].iloc[:split])
    X_te_tf = vec.transform(m["meal_name"].iloc[split:])
    ridge_res = {}
    for ti, tname in enumerate(["calories", "protein_g", "sodium_mg"]):
        rg = Ridge(alpha=3.0).fit(X_tr_tf, y_raw[:split, ti])
        pred = rg.predict(X_te_tf)
        ridge_res[tname] = (
            mean_absolute_error(y_raw[split:, ti], pred),
            r2_score(y_raw[split:, ti], pred),
        )

    # Train lightweight Graph Transformer
    model = MealGraphTransformer(vocab_size=len(vocab), d_model=32, n_heads=4, dropout=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
    loss_fn = nn.SmoothL1Loss()

    tr_ds = TensorDataset(torch.tensor(X_ids[:split]), torch.tensor(y_sc[:split]))
    tr_dl = DataLoader(tr_ds, batch_size=64, shuffle=True)

    model.train()
    for epoch in range(28):
        for bx, by in tr_dl:
            opt.zero_grad()
            pred, _ = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        te_pred_sc, te_attn = model(torch.tensor(X_ids[split:]), need_weights=True)
    te_pred = y_scaler.inverse_transform(te_pred_sc.numpy())

    gt_res = {}
    print("\n  Chronological Test Set Performance (20% future meals):")
    print(f"    {'Target':11s} | {'GraphTrans MAE':>14s} {'R²':>7s} | {'Ridge MAE':>10s} {'R²':>7s}")
    for ti, (tname, unit) in enumerate([("calories", "kcal"), ("protein_g", "g"), ("sodium_mg", "mg")]):
        mae = mean_absolute_error(y_raw[split:, ti], te_pred[:, ti])
        r2 = r2_score(y_raw[split:, ti], te_pred[:, ti])
        gt_res[tname] = (mae, r2)
        rmae, rr2 = ridge_res[tname]
        print(f"    {tname:11s} | {mae:10.1f} {unit:4s} {r2:+7.3f} | {rmae:6.1f} {unit:4s} {rr2:+7.3f}")

    # Extract strongest learned cross-ingredient attention pairs
    pair_sum = defaultdict(float)
    pair_cnt = defaultdict(int)
    attn_np = te_attn.numpy()
    te_ids = X_ids[split:]
    for b in range(len(te_ids)):
        ids_b = te_ids[b]
        valid = [k for k in range(max_len) if ids_b[k] != 0]
        if len(valid) < 2:
            continue
        for i in valid:
            for j in valid:
                if i == j:
                    continue
                a, c = sorted([i2v[ids_b[i]], i2v[ids_b[j]]])
                pair_sum[(a, c)] += float(attn_np[b, i + 1, j + 1])
                pair_cnt[(a, c)] += 1

    top_pairs = [
        (pair_sum[k] / pair_cnt[k], pair_cnt[k], k[0], k[1])
        for k in pair_cnt if pair_cnt[k] >= 6
    ]
    top_pairs.sort(reverse=True)
    print("\n  Top Learned Ingredient Synergy Pairs (avg self-attention, n>=6):")
    for sc, cnt, a, b in top_pairs[:8]:
        print(f"    {a:12s} ↔ {b:12s} | avg attn={sc:.3f} (n={cnt})")

    return gt_res, ridge_res, top_pairs[:8]


# ------------------------------------------------------------------------------
# PLOT
# ------------------------------------------------------------------------------
def make_plot(era_corrs, era_metrics, node_labels, pcorr, glasso_labels, T, vocab, emb, gt_res, ridge_res):
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.0))
    fig.suptitle(
        "Advanced Graph Suite: Era Rewiring, Graphical Lasso MST, Node2Vec & Meal Graph Transformer",
        fontsize=13.0, fontweight="bold", y=0.98,
    )

    # Panel 1: Dynamic Graph Era Comparison (Fiedler & Edge Rewiring diff: Recent - Peak)
    ax = axes[0, 0]
    peak_k = "Peak_2026 (Aug-Sep)"
    rec_k = "Recent_2026 (Nov-Dec)"
    diff_mat = era_corrs[rec_k].values - era_corrs[peak_k].values
    im = ax.imshow(diff_mat, cmap="coolwarm", vmin=-0.6, vmax=0.6)
    ax.set_xticks(range(len(node_labels)))
    ax.set_yticks(range(len(node_labels)))
    ax.set_xticklabels(node_labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(node_labels, fontsize=8)
    ax.set_title("Dynamic Graph Shift: Recent (Nov–Dec) − Peak (Aug–Sep)", fontsize=10.5, fontweight="bold", pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)

    # Panel 2: Graphical Lasso MST Skeleton
    ax = axes[0, 1]
    pos = nx.spring_layout(T, seed=7, weight="weight", k=1.2)
    edge_colors = ["#22c55e" if d["signed"] >= 0 else "#f87171" for _, _, d in T.edges(data=True)]
    edge_widths = [1.5 + 7.5 * d["weight"] for _, _, d in T.edges(data=True)]
    nx.draw_networkx_nodes(T, pos, ax=ax, node_color="#1e293b", edgecolors="#38bdf8", node_size=950, linewidths=2.0)
    nx.draw_networkx_edges(T, pos, ax=ax, edge_color=edge_colors, width=edge_widths, alpha=0.9)
    nx.draw_networkx_labels(T, pos, ax=ax, font_color="#f8fafc", font_size=8.8, font_weight="bold")
    edge_lbl = {(u, v): f"{d['signed']:+.2f}" for u, v, d in T.edges(data=True)}
    nx.draw_networkx_edge_labels(T, pos, edge_labels=edge_lbl, ax=ax, font_size=7.5,
                                 font_color="#e2e8f0", bbox=dict(facecolor="#0f1117", edgecolor="none", alpha=0.75))
    ax.set_title("Graphical Lasso MST (Direct Partial Correlations, n=1,525)", fontsize=10.5, fontweight="bold", pad=8)
    ax.axis("off")

    # Panel 3: Node2Vec Ingredient Embedding 2D projection (top 2 dims)
    ax = axes[1, 0]
    x2, y2 = emb[:, 0], emb[:, 1]
    ax.scatter(x2, y2, s=34, alpha=0.65, color="#38bdf8", edgecolors="none")
    highlight = {"chicken", "rice", "eggs", "yogurt", "pasta", "salmon", "avocado",
                 "beef", "bread", "cheese", "coffee", "banana", "oats", "potatoes", "salad", "tofu"}
    for i, w in enumerate(vocab):
        if w in highlight:
            ax.scatter(x2[i], y2[i], s=70, color="#f59e0b", zorder=4)
            ax.text(x2[i] + 0.012, y2[i] + 0.012, w, fontsize=7.8, color="#fef3c7", fontweight="bold")
    ax.set_title("Node2Vec Meal-Ingredient Map (PPMI-SVD of Biased Walks)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Embedding Dim 1")
    ax.set_ylabel("Embedding Dim 2")
    ax.grid(True, alpha=0.4)

    # Panel 4: Meal Graph Transformer vs Ridge R²
    ax = axes[1, 1]
    targets = ["calories", "protein_g", "sodium_mg"]
    x_pos = np.arange(len(targets))
    w_bar = 0.34
    gt_r2 = [gt_res[t][1] for t in targets]
    rg_r2 = [ridge_res[t][1] for t in targets]
    b1 = ax.bar(x_pos - w_bar / 2, gt_r2, width=w_bar, color="#a78bfa", label="Graph Transformer (4-head)")
    b2 = ax.bar(x_pos + w_bar / 2, rg_r2, width=w_bar, color="#38bdf8", label="Ridge TF-IDF Baseline")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=8.2, color="#f8fafc")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Calories", "Protein (g)", "Sodium (mg)"])
    ax.set_ylabel("Test R² (Chronological 20% Future Meals)")
    ax.set_ylim(0, max(max(gt_r2), max(rg_r2)) + 0.16)
    ax.set_title("Meal–Ingredient Graph Transformer vs Ridge Baseline", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="#0f1117", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = os.path.join(ART_DIR, "advanced_graph_suite.png")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved plot: {out_path}")


def main():
    df = load_whoop_google()
    meals = load_meals()
    era_corrs, era_metrics, node_labels, _ = run_1_dynamic_graphs(df)
    pcorr, glasso_labels, T, _ = run_2_glasso_mst(df)
    vocab, emb, _ = run_3_node2vec(meals)
    gt_res, ridge_res, _ = run_4_meal_graph_transformer(meals)
    make_plot(era_corrs, era_metrics, node_labels, pcorr, glasso_labels, T, vocab, emb, gt_res, ridge_res)


if __name__ == "__main__":
    main()
