#!/usr/bin/env python3
"""
All-Feature Multi-Modal Glucose Prediction Benchmark:
  Combines WHOOP, Pixel Watch, Garmin, Running/Biomechanics, Clean Macroscope Nutrition
  (with pharmacokinetic meal absorption kernels), WHOOP Journal, and Circadian Harmonics.

  Models Benchmarked (Strict Date-Grouped 5-Fold CV for Hourly, LOOCV for Daily/Overnight):
    1. Ridge Regression
    2. ExtraTrees Regressor
    3. XGBoost Regressor
    4. LightGBM Regressor
    5. PyTorch Tabular ResNet (LayerNorm + SiLU + Residual + CosineAnnealing)
    6. PyTorch Bi-GRU Sequence Model (12h sliding multi-modal window)
    7. PyTorch Multi-Head Self-Attention Transformer (12h sliding multi-modal window)
"""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import json
import os
import sqlite3
import warnings
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("glucose", "run_multimodal_glucose_dl")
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


# ==============================================================================
# PYTORCH ARCHITECTURES
# ==============================================================================
class TabularResNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.in_proj(x)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.head(h).squeeze(-1)


class GlucoseTransformer(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2, seq_len: int = 12, dropout: float = 0.15):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (B, T, F)
        h = self.proj(x) + self.pos_emb[:, :x.size(1), :]
        h = self.encoder(h)
        h = self.norm(h[:, -1, :])  # predict target at final step t
        return self.head(h).squeeze(-1)


class GlucoseBiGRU(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 48, num_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden * 2)
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        h = self.norm(out[:, -1, :])
        return self.head(h).squeeze(-1)


def train_torch_regressor(model_fn, X_tr, y_tr, X_te, epochs=80, batch_size=64, lr=2e-3, wd=1e-3):
    y_mean, y_std = float(y_tr.mean()), float(y_tr.std() + 1e-6)
    y_tr_n = (y_tr - y_mean) / y_std

    ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr_n, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = model_fn()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for bx, by in dl:
            opt.zero_grad()
            pred = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        preds_n = model(torch.tensor(X_te, dtype=torch.float32)).numpy()
    return preds_n * y_std + y_mean


# ==============================================================================
# FEATURE ENGINEERING ACROSS ALL TABLES
# ==============================================================================
def build_multimodal_data():
    conn = sqlite3.connect(DB_PATH)

    # 1. CGM (Dexcom Stelo)
    raw = pd.read_sql("SELECT value_num AS mgdl, raw_json FROM google_data_points WHERE data_type='blood-glucose'", conn)
    est = timezone(timedelta(hours=-5))
    ts_list = [
        datetime.fromisoformat(json.loads(s)["bloodGlucose"]["sampleTime"]["physicalTime"].replace("Z", "+00:00"))
        .astimezone(est).replace(tzinfo=None)
        for s in raw["raw_json"]
    ]
    raw["ts"] = pd.to_datetime(ts_list)
    raw["date"] = raw["ts"].dt.strftime("%Y-%m-%d")
    raw["hour"] = raw["ts"].dt.hour
    cgm = raw.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    cgm["gap_days"] = cgm["ts"].diff().dt.total_seconds().fillna(0) / 86400.0
    cgm["block"] = (cgm["gap_days"] > 7).cumsum() + 1

    # 2. WHOOP + lags + 3-day rolling
    dw = pd.read_sql("SELECT * FROM daily_whoop ORDER BY date", conn)
    dw_num_cols = [
        "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "spo2_pct", "skin_temp_c",
        "respiratory_rate", "day_strain", "energy_burned_kj", "sleep_duration_min",
        "sleep_efficiency_pct", "sleep_performance_pct", "rem_min", "deep_min",
        "light_min", "awake_min", "restorative_sleep_pct", "sleep_need_min",
        "sleep_debt_min", "sleep_consistency_pct", "avg_hr_bpm", "max_hr_bpm"
    ]
    for c in ["rhr_bpm", "hrv_rmssd_ms", "skin_temp_c", "recovery_score", "day_strain", "sleep_debt_min"]:
        dw[f"{c}_lag1"] = dw[c].shift(1)
        dw[f"{c}_roll3"] = dw[c].rolling(3, min_periods=1).mean()

    # 3. Google / Pixel Watch + google_data_points daily rollups
    dg = pd.read_sql("""
        SELECT date, steps, pixel_rhr, pixel_hrv_ms, pixel_resp_rate, vo2_max AS pix_vo2,
               calories_burned, pixel_skin_temp_c, pixel_temp_dev_c
        FROM daily_google ORDER BY date
    """, conn)
    gdp = pd.read_sql("""
        SELECT date, data_type, AVG(value_num) AS val
        FROM google_data_points
        WHERE data_type IN ('weight', 'body-fat', 'active-zone-minutes', 'oxygen-saturation')
        GROUP BY date, data_type
    """, conn)
    gdp_w = gdp.pivot(index="date", columns="data_type", values="val").reset_index()
    gdp_w.columns = ["date"] + [f"gdp_{c.replace('-', '_')}" for c in gdp_w.columns[1:]]

    # 4. Garmin daily + runs/activities
    gar = pd.read_sql("""
        SELECT date, vo2_max AS gar_vo2, weight_lbs AS gar_weight, rhr_bpm AS gar_rhr,
               stress_avg, body_battery_high, body_battery_low
        FROM daily_garmin ORDER BY date
    """, conn)
    act = pd.read_sql("""
        SELECT date, source, start_time, activity_type, distance_km, duration_min,
               avg_pace_min_per_mi, avg_hr, avg_power_w, avg_cadence_spm, whoop_strain, raw_json
        FROM activities ORDER BY date, start_time
    """, conn)
    gar_runs = act[(act["source"] == "garmin") & (act["activity_type"].str.lower().str.contains("run", na=False))].copy()
    gar_runs["gct_ms"] = gar_runs["raw_json"].apply(lambda s: json.loads(s).get("avgGroundContactTime") if s else np.nan)
    gar_runs["vert_ratio"] = gar_runs["raw_json"].apply(lambda s: json.loads(s).get("avgVerticalRatio") if s else np.nan)
    run_daily = gar_runs.groupby("date").agg(
        run_min=("duration_min", "sum"),
        run_dist_km=("distance_km", "sum"),
        run_pace=("avg_pace_min_per_mi", "mean"),
        run_avg_hr=("avg_hr", "mean"),
        run_power_w=("avg_power_w", "mean"),
        run_cadence=("avg_cadence_spm", "mean"),
        run_gct_ms=("gct_ms", "mean"),
        run_vert_ratio=("vert_ratio", "mean"),
    ).reset_index()
    act_daily = act[act["source"] == "whoop"].groupby("date").agg(
        whoop_workout_min=("duration_min", "sum"),
        whoop_workout_strain=("whoop_strain", "max"),
    ).reset_index()

    # 5. Nutrition (Macroscope clean)
    meals = pd.read_sql("""
        SELECT date, logged_at, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g, sodium_mg, is_after_8pm
        FROM nutrition_logs WHERE source='macroscope' ORDER BY logged_at
    """, conn)
    meals["ts"] = pd.to_datetime(meals["logged_at"], errors="coerce")
    nut_daily = meals.groupby("date").agg(
        nut_calories=("calories", "sum"),
        nut_carbs_g=("carbs_g", "sum"),
        nut_sugar_g=("sugar_g", "sum"),
        nut_fiber_g=("fiber_g", "sum"),
        nut_protein_g=("protein_g", "sum"),
        nut_fat_g=("fat_g", "sum"),
        nut_sodium_mg=("sodium_mg", "sum"),
        nut_late_meals=("is_after_8pm", "sum"),
    ).reset_index()

    # 6. WHOOP Journal
    j_qs = {
        "Feeling sick or ill?": "j_sick",
        "Experienced stress?": "j_stress",
        "Worked from home?": "j_wfh",
        "Spent time on work video calls?": "j_video_calls",
        "Did Zone 2 cardio?": "j_zone2",
        "Consumed added sugar?": "j_added_sugar",
        "Avoided processed foods?": "j_avoided_proc",
        "Hydrated sufficiently?": "j_hydrated",
        "Have any alcoholic drinks?": "j_alcohol",
        "Saw direct sunlight upon waking up?": "j_sunlight",
        "Viewed a screen device in bed?": "j_screen_bed",
        "Worked late?": "j_worked_late",
        "Experienced jet lag?": "j_jet_lag",
    }
    j_raw = pd.read_sql("SELECT date, question, answered_yes FROM whoop_journal", conn)
    conn.close()

    j_sub = j_raw[j_raw["question"].isin(j_qs.keys())].copy()
    j_sub["col"] = j_sub["question"].map(j_qs)
    j_wide = j_sub.pivot_table(index="date", columns="col", values="answered_yes", aggfunc="max").reset_index()
    j_tot = j_raw.groupby("date")["answered_yes"].sum().reset_index(name="j_total_yes")

    # Daily CGM targets
    daily_cgm = cgm.groupby("date").agg(
        block=("block", "first"),
        n_pts=("mgdl", "count"),
        mean_glu=("mgdl", "mean"),
    ).reset_index()
    overnight = cgm[(cgm["hour"] >= 0) & (cgm["hour"] < 6)].groupby("date").agg(on_mean=("mgdl", "mean")).reset_index()
    daily_cgm = daily_cgm.merge(overnight, on="date", how="left")
    daily_cgm = daily_cgm[daily_cgm["n_pts"] >= 100].copy()

    # Merge all daily tables
    df = daily_cgm.merge(dw, on="date", how="inner")
    for tbl in [dg, gdp_w, gar, run_daily, act_daily, nut_daily, j_wide, j_tot]:
        df = df.merge(tbl, on="date", how="left")

    # Fill run_min/workout_min NaNs with 0 where no workout occurred
    for zc in ["run_min", "run_dist_km", "whoop_workout_min", "whoop_workout_strain"]:
        if zc in df.columns:
            df[zc] = df[zc].fillna(0.0)

    df = df.sort_values("date").reset_index(drop=True)
    dt_idx = pd.to_datetime(df["date"])
    df["dow_sin"] = np.sin(2 * np.pi * dt_idx.dt.dayofweek / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dt_idx.dt.dayofweek / 7.0)
    df["is_weekend"] = (dt_idx.dt.dayofweek >= 5).astype(float)

    # Hourly CGM table + Pharmacokinetic Meal Kernels + Run Timing
    hourly = cgm[cgm["date"].isin(set(df["date"]))].groupby(["date", "hour"]).agg(
        hr_mean_glu=("mgdl", "mean"),
    ).reset_index()
    hourly["ts_hr"] = pd.to_datetime(hourly["date"]) + pd.to_timedelta(hourly["hour"], unit="h") + pd.Timedelta(minutes=30)

    # Compute pharmacokinetic meal absorption & run proximity per hour
    meals_valid = meals.dropna(subset=["ts"]).copy()
    runs_valid = gar_runs.dropna(subset=["start_time"]).copy()
    runs_valid["st"] = pd.to_datetime(runs_valid["start_time"], errors="coerce")
    runs_valid["et"] = runs_valid["st"] + pd.to_timedelta(runs_valid["duration_min"].fillna(45), unit="m")

    meal_carb_45, meal_carb_120, meal_sugar_45, meal_prot_180, hrs_since_meal = [], [], [], [], []
    is_run_hr, hrs_since_run = [], []
    for t_hr in hourly["ts_hr"]:
        # Meals in past 8 hours
        m_win = meals_valid[(meals_valid["ts"] <= t_hr) & (meals_valid["ts"] >= t_hr - pd.Timedelta(hours=8))]
        if len(m_win) > 0:
            dt_m = (t_hr - m_win["ts"]).dt.total_seconds().values / 60.0  # minutes
            meal_carb_45.append(float(np.sum(m_win["carbs_g"].values * np.exp(-dt_m / 45.0))))
            meal_carb_120.append(float(np.sum(m_win["carbs_g"].values * np.exp(-dt_m / 120.0))))
            meal_sugar_45.append(float(np.sum(m_win["sugar_g"].values * np.exp(-dt_m / 45.0))))
            meal_prot_180.append(float(np.sum(m_win["protein_g"].values * np.exp(-dt_m / 180.0))))
            hrs_since_meal.append(float(np.min(dt_m) / 60.0))
        else:
            meal_carb_45.append(0.0)
            meal_carb_120.append(0.0)
            meal_sugar_45.append(0.0)
            meal_prot_180.append(0.0)
            hrs_since_meal.append(8.0)

        # Runs
        r_active = runs_valid[(runs_valid["st"] <= t_hr) & (runs_valid["et"] >= t_hr - pd.Timedelta(minutes=30))]
        is_run_hr.append(1.0 if len(r_active) > 0 else 0.0)
        r_past = runs_valid[(runs_valid["et"] <= t_hr) & (runs_valid["et"] >= t_hr - pd.Timedelta(hours=24))]
        if len(r_past) > 0:
            hrs_since_run.append(float((t_hr - r_past["et"].max()).total_seconds() / 3600.0))
        else:
            hrs_since_run.append(24.0)

    hourly["meal_carb_45"] = meal_carb_45
    hourly["meal_carb_120"] = meal_carb_120
    hourly["meal_sugar_45"] = meal_sugar_45
    hourly["meal_prot_180"] = meal_prot_180
    hourly["hrs_since_meal"] = hrs_since_meal
    hourly["is_run_hr"] = is_run_hr
    hourly["hrs_since_run"] = hrs_since_run

    hourly["sin_hr"] = np.sin(2 * np.pi * hourly["hour"] / 24.0)
    hourly["cos_hr"] = np.cos(2 * np.pi * hourly["hour"] / 24.0)
    hourly["sin_hr2"] = np.sin(4 * np.pi * hourly["hour"] / 24.0)
    hourly["cos_hr2"] = np.cos(4 * np.pi * hourly["hour"] / 24.0)

    hdf = hourly.merge(df.drop(columns=["n_pts", "mean_glu", "on_mean"]), on="date", how="inner")
    hdf = hdf.sort_values(["date", "hour"]).reset_index(drop=True)

    return df, hdf


def build_sequences(hdf_sub, feat_cols, seq_len=12):
    """Build (N, seq_len, F) sequences grouped by contiguous date blocks without crossing gaps."""
    X_raw = hdf_sub[feat_cols].values
    y = hdf_sub["hr_mean_glu"].values
    dates = hdf_sub["date"].values
    ts = hdf_sub["ts_hr"].values
    n = len(hdf_sub)
    seqs = np.zeros((n, seq_len, len(feat_cols)), dtype=np.float32)
    for i in range(n):
        for k in range(seq_len):
            idx = i - (seq_len - 1 - k)
            if idx >= 0 and (ts[i] - ts[idx]) <= np.timedelta64(seq_len + 2, "h"):
                seqs[i, k] = X_raw[idx]
            else:
                seqs[i, k] = X_raw[max(0, i)]
    return seqs, y, dates


def main():
    df, hdf = build_multimodal_data()

    drop_cols = {"date", "block", "n_pts", "mean_glu", "on_mean", "hour", "ts_hr", "hr_mean_glu"}
    daily_feats = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().sum() >= 5]
    hourly_feats = [c for c in hdf.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(hdf[c]) and hdf[c].notna().sum() >= 50]

    print("=" * 84)
    print(f"ALL-FEATURE MULTI-MODAL BENCHMARK | Daily feats: {len(daily_feats)} | Hourly feats: {len(hourly_feats)}")
    print("=" * 84)

    # ==========================================================================
    # TRACK A: HOURLY GLUCOSE (5-Fold Date-Grouped CV, n=1074 hours)
    # ==========================================================================
    gkf = GroupKFold(n_splits=5)
    X_h_raw = hdf[hourly_feats].values
    y_h = hdf["hr_mean_glu"].values
    groups_h = hdf["date"].values

    imp_h = SimpleImputer(strategy="median")
    sc_h = StandardScaler()

    tabular_models = {
        "Ridge": lambda: RidgeCV(alphas=np.logspace(-1, 3, 25)),
        "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=250, max_depth=8, random_state=42, n_jobs=2),
        "XGBoost": lambda: xgb.XGBRegressor(n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=2),
        "LightGBM": lambda: lgb.LGBMRegressor(n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, verbose=-1, n_jobs=2),
    }

    hourly_results = {}
    for name, m_fn in tabular_models.items():
        preds = np.zeros_like(y_h, dtype=float)
        for tr, te in gkf.split(X_h_raw, y_h, groups_h):
            Xtr = sc_h.fit_transform(imp_h.fit_transform(X_h_raw[tr]))
            Xte = sc_h.transform(imp_h.transform(X_h_raw[te]))
            m = m_fn()
            m.fit(Xtr, y_h[tr])
            preds[te] = m.predict(Xte)
        hourly_results[name] = preds

    # PyTorch Tabular ResNet
    preds_res = np.zeros_like(y_h, dtype=float)
    for tr, te in gkf.split(X_h_raw, y_h, groups_h):
        Xtr = sc_h.fit_transform(imp_h.fit_transform(X_h_raw[tr]))
        Xte = sc_h.transform(imp_h.transform(X_h_raw[te]))
        preds_res[te] = train_torch_regressor(lambda: TabularResNet(Xtr.shape[1], hidden=128, dropout=0.25), Xtr, y_h[tr], Xte, epochs=75, batch_size=64, lr=1.5e-3)
    hourly_results["PyTorch ResNet"] = preds_res

    # Sequence Models (12h sliding window): Bi-GRU & Transformer
    # Impute & scale full matrix inside each fold before windowing
    seq_len = 12
    preds_gru = np.zeros_like(y_h, dtype=float)
    preds_trf = np.zeros_like(y_h, dtype=float)
    for tr, te in gkf.split(X_h_raw, y_h, groups_h):
        X_all_scaled = sc_h.fit_transform(imp_h.fit_transform(X_h_raw[tr]))
        # Transform whole timeline using fold's imputer/scaler (no target leakage)
        X_full = sc_h.transform(imp_h.transform(X_h_raw))
        hdf_tmp = hdf[["date", "ts_hr", "hr_mean_glu"]].copy()
        for j_idx, fc in enumerate(hourly_feats):
            hdf_tmp[fc] = X_full[:, j_idx]
        seqs_all, _, _ = build_sequences(hdf_tmp, hourly_feats, seq_len=seq_len)

        preds_gru[te] = train_torch_regressor(
            lambda: GlucoseBiGRU(len(hourly_feats), hidden=48, num_layers=2, dropout=0.2),
            seqs_all[tr], y_h[tr], seqs_all[te], epochs=65, batch_size=64, lr=1.5e-3
        )
        preds_trf[te] = train_torch_regressor(
            lambda: GlucoseTransformer(len(hourly_feats), d_model=64, nhead=4, num_layers=2, seq_len=seq_len, dropout=0.2),
            seqs_all[tr], y_h[tr], seqs_all[te], epochs=65, batch_size=64, lr=1.5e-3
        )
    hourly_results["PyTorch Bi-GRU"] = preds_gru
    hourly_results["PyTorch Transformer"] = preds_trf

    print("\n--- TRACK A: HOURLY GLUCOSE (5-Fold Date-Grouped CV, n=%d hours) ---" % len(y_h))
    hr_summary = []
    for name, pr in hourly_results.items():
        r2 = r2_score(y_h, pr)
        mae = mean_absolute_error(y_h, pr)
        rmse = root_mean_squared_error(y_h, pr)
        r_c = np.corrcoef(y_h, pr)[0, 1]
        # Within-era correlation
        tmp = pd.DataFrame({"y": y_h, "p": pr, "b": hdf["block"].values})
        tmp["y_dm"] = tmp["y"] - tmp.groupby("b")["y"].transform("mean")
        tmp["p_dm"] = tmp["p"] - tmp.groupby("b")["p"].transform("mean")
        rw = np.corrcoef(tmp["y_dm"], tmp["p_dm"])[0, 1]
        hr_summary.append({"Model": name, "R2": r2, "r": r_c, "r_within_era": rw, "MAE": mae, "RMSE": rmse})
    hr_df = pd.DataFrame(hr_summary).sort_values("R2", ascending=False)
    print(hr_df.round(3).to_string(index=False))

    # ==========================================================================
    # TRACK B: OVERNIGHT FASTING & DAILY MEAN GLUCOSE (LOOCV, n=45 days)
    # ==========================================================================
    X_d_raw = df[daily_feats].values
    loo = LeaveOneOut()
    daily_models = {
        "Ridge": lambda: RidgeCV(alphas=np.logspace(-1, 3, 25)),
        "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=250, max_depth=5, random_state=42, n_jobs=2),
        "XGBoost": lambda: xgb.XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, random_state=42, n_jobs=2),
        "LightGBM": lambda: lgb.LGBMRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6, random_state=42, verbose=-1, n_jobs=2),
    }

    for tgt, tlabel in [("on_mean", "Overnight Fasting Glucose (00-06h)"), ("mean_glu", "Daily 24h Mean Glucose")]:
        valid = df[tgt].notna().values
        X_d_sub = X_d_raw[valid]
        y_d = df.loc[valid, tgt].values
        b_d = df.loc[valid, "block"].values
        print(f"\n--- TRACK B: {tlabel} (LOOCV, n={len(y_d)} days, {len(daily_feats)} features) ---")
        d_rows = []
        for name, m_fn in daily_models.items():
            preds = np.zeros_like(y_d, dtype=float)
            for tr, te in loo.split(X_d_sub):
                Xtr = sc_h.fit_transform(imp_h.fit_transform(X_d_sub[tr]))
                Xte = sc_h.transform(imp_h.transform(X_d_sub[te]))
                m = m_fn()
                m.fit(Xtr, y_d[tr])
                preds[te] = m.predict(Xte)
            tmp = pd.DataFrame({"y": y_d, "p": preds, "b": b_d})
            tmp["y_dm"] = tmp["y"] - tmp.groupby("b")["y"].transform("mean")
            tmp["p_dm"] = tmp["p"] - tmp.groupby("b")["p"].transform("mean")
            rw = np.corrcoef(tmp["y_dm"], tmp["p_dm"])[0, 1]
            d_rows.append({"Model": name, "R2": r2_score(y_d, preds), "r": np.corrcoef(y_d, preds)[0,1], "r_within_era": rw, "MAE": mean_absolute_error(y_d, preds)})
        print(pd.DataFrame(d_rows).sort_values("R2", ascending=False).round(3).to_string(index=False))

    # ==========================================================================
    # PLOT: Model Benchmark Comparison + Best Hourly Trajectory Sample
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    hr_plot = hr_df.sort_values("R2", ascending=True)
    cols = ["#a78bfa" if "PyTorch" in m else "#38bdf8" for m in hr_plot["Model"]]
    bars = axes[0].barh(range(len(hr_plot)), hr_plot["R2"], color=cols, height=0.58)
    axes[0].set_yticks(range(len(hr_plot)))
    axes[0].set_yticklabels(hr_plot["Model"], fontsize=9.5)
    axes[0].set_xlabel("Date-Grouped 5-Fold CV R² (Hourly Glucose)")
    axes[0].set_xlim(0, max(hr_plot["R2"]) * 1.22)
    axes[0].set_title(f"All-Feature Hourly Glucose Benchmark ({len(hourly_feats)} Features)", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)
    for b, (_, row) in zip(bars, hr_plot.iterrows()):
        axes[0].text(b.get_width() + 0.012, b.get_y() + b.get_height()/2,
                     f"R²={row['R2']:.3f} | MAE={row['MAE']:.1f}", va="center", fontsize=8.5)

    # Right: Best model predicted vs actual across 2 sample days (1 healthy May 2025 + 1 Jan 2026)
    best_m = hr_df.iloc[0]["Model"]
    best_p = hourly_results[best_m]
    hdf["pred_best"] = best_p
    sample_dates = ["2025-05-24", "2026-01-17"]
    s_df = hdf[hdf["date"].isin(sample_dates)].reset_index(drop=True)
    axes[1].plot(range(len(s_df)), s_df["hr_mean_glu"], color="#34d399", linewidth=2.2, marker="o", markersize=3.5, label="Actual Stelo CGM")
    axes[1].plot(range(len(s_df)), s_df["pred_best"], color="#f472b6", linewidth=2.0, linestyle="--", marker="x", markersize=3.5, label=f"{best_m} Out-of-Fold Pred")
    axes[1].axvline(len(s_df[s_df["date"] == "2025-05-24"]) - 0.5, color="#64748b", linestyle=":", linewidth=1.5)
    axes[1].set_xlabel("Hour Index (Left: Healthy 2025-05-24 | Right: Illness+Diet 2026-01-17)")
    axes[1].set_ylabel("Hourly Glucose (mg/dL)")
    axes[1].set_title(f"Out-of-Fold Trajectory: {best_m} (Healthy vs. Illness Day)", fontweight="bold")
    axes[1].legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    p_out = os.path.join(ART_DIR, "multimodal_dl_glucose_benchmark.png")
    plt.savefig(p_out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {p_out}")


if __name__ == "__main__":
    main()
