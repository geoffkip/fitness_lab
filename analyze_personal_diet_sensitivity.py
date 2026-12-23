#!/usr/bin/env python3
"""
Personal "Eat For Your Body" / Glycemic Sensitivity Analysis
============================================================
Groups all CGM-paired meals (n=97) by actual food categories from `meal_name`,
controls for carb load, pre-meal glucose, time of day, and era, and measures
which food types spike YOU more vs. less than expected.
"""

import os
import sys
import sqlite3
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/antigravity")
from run_glucofm_style_model import load_all_cgm_5min

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"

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


def classify_meal(text):
    t = text.lower()
    cats = []
    if any(k in t for k in ["juice", "soda", "lemonade", "coca", "sprite", "latte", "boba"]):
        cats.append("Liquid Sugar / Juice")
    if any(k in t for k in ["rice", "noodle", "pasta", "fettuccine", "pancit", "bihon", "ramen", "spaghetti", "udon"]):
        cats.append("Rice & Noodles / Pasta")
    if any(k in t for k in ["chocolate", "cookie", "cake", "candy", "ferrero", "ice cream", "brownie", "donut", "crisp treat", "bar"]):
        cats.append("Sweets / Chocolate / Cookies")
    if any(k in t for k in ["bread", "toast", "muffin", "pita", "pizza", "sandwich", "bagel", "tortilla", "burger", "bun", "croissant"]):
        cats.append("Bread / Toast / Pizza / Pita")
    if any(k in t for k in ["injera", "ethiopian", "wat"]):
        cats.append("Ethiopian / Injera")
    if any(k in t for k in ["mandarin", "blueberry", "blueberries", "blackberries", "apple", "banana", "orange", "fruit", "yogurt", "berry", "oat"]):
        cats.append("Fruit / Yogurt / Oats")
    if any(k in t for k in ["chicken", "beef", "lamb", "fish", "cod", "salmon", "egg", "steak", "pork", "shrimp", "shawarma", "salad", "broccoli", "spinach", "avocado"]):
        cats.append("Protein / Meat / Eggs / Veg")
    if not cats:
        cats.append("Mixed / Other")
    return cats


def main():
    df_cgm = load_all_cgm_5min()
    cgm_ts = df_cgm["ts_est"].values
    cgm_bg = df_cgm["bg"].values

    conn = sqlite3.connect(DB_PATH)
    df_nut = pd.read_sql(
        "SELECT date, logged_at, meal_name, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g "
        "FROM nutrition_logs WHERE date >= '2025-05-01' ORDER BY logged_at",
        conn,
    )
    conn.close()

    df_nut["ts"] = pd.to_datetime(df_nut["logged_at"], errors="coerce")
    df_nut = df_nut.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)

    # Cluster into meals within 30 min
    meals, cur = [], []
    for _, r in df_nut.iterrows():
        if not cur or (r["ts"] - cur[-1]["ts"]).total_seconds() <= 1800:
            cur.append(r)
        else:
            meals.append(cur)
            cur = [r]
    if cur:
        meals.append(cur)

    rows = []
    for grp in meals:
        g = pd.DataFrame(grp)
        cals = float(g["calories"].sum())
        carbs = float(g["carbs_g"].sum())
        if carbs < 10.0 and cals < 150.0:
            continue
        t0_dt = g["ts"].min()
        t0 = np.datetime64(t0_dt)
        i0 = np.searchsorted(cgm_ts, t0 - np.timedelta64(15, "m"), side="left")
        i_pre = np.searchsorted(cgm_ts, t0 + np.timedelta64(5, "m"), side="right")
        i_end = np.searchsorted(cgm_ts, t0 + np.timedelta64(120, "m"), side="right")
        if i_pre - i0 < 1 or i_end - i_pre < 6:
            continue

        bg0 = float(np.mean(cgm_bg[i0:i_pre]))
        post_ts = cgm_ts[i_pre:i_end]
        post_bg = cgm_bg[i_pre:i_end]
        mins = (post_ts - t0).astype("timedelta64[s]").astype(float) / 60.0
        peak_bg = float(np.max(post_bg))
        delta_peak = peak_bg - bg0
        iauc = float(np.trapezoid(np.maximum(0.0, post_bg - bg0), mins))
        full_text = " | ".join(g["meal_name"].astype(str).tolist())

        rows.append({
            "date": t0_dt.strftime("%Y-%m-%d"),
            "hour": t0_dt.hour + t0_dt.minute / 60.0,
            "is_evening": int(t0_dt.hour >= 17),
            "is_jan26": int("2026-01-01" <= t0_dt.strftime("%Y-%m-%d") < "2026-12-01"),
            "full_text": full_text,
            "cats": classify_meal(full_text),
            "calories": cals,
            "carbs_g": carbs,
            "sugar_g": float(g["sugar_g"].sum()),
            "protein_g": float(g["protein_g"].sum()),
            "fat_g": float(g["fat_g"].sum()),
            "fiber_g": float(g["fiber_g"].fillna(0).sum()),
            "bg0": bg0,
            "peak_bg": peak_bg,
            "delta_peak": delta_peak,
            "iauc": iauc,
            "delta_per_g": delta_peak / max(1.0, carbs),
        })

    df_m = pd.DataFrame(rows)

    # Fit baseline expected spike from (carbs_g, bg0, is_evening, is_jan26)
    X_base = df_m[["carbs_g", "bg0", "is_evening", "is_jan26"]].values
    m_base = Ridge(alpha=10.0).fit(X_base, df_m["delta_peak"].values)
    df_m["expected_delta"] = m_base.predict(X_base)
    df_m["excess_delta"] = df_m["delta_peak"] - df_m["expected_delta"]

    # Explode by food category
    cat_rows = []
    for _, r in df_m.iterrows():
        for c in r["cats"]:
            cat_rows.append({
                "category": c,
                "carbs_g": r["carbs_g"],
                "delta_peak": r["delta_peak"],
                "expected_delta": r["expected_delta"],
                "excess_delta": r["excess_delta"],
                "iauc": r["iauc"],
                "delta_per_g": r["delta_per_g"],
            })
    cdf = pd.DataFrame(cat_rows)
    summary = cdf.groupby("category").agg(
        n_meals=("delta_peak", "count"),
        mean_carbs=("carbs_g", "mean"),
        mean_delta=("delta_peak", "mean"),
        excess_vs_expected=("excess_delta", "mean"),
        delta_per_g=("delta_per_g", "mean"),
        mean_iauc=("iauc", "mean"),
    ).sort_values("excess_vs_expected", ascending=False).round(2)

    print("=" * 92)
    print(f"PERSONAL GLYCEMIC SENSITIVITY BY FOOD TYPE (n={len(df_m)} CGM-Paired Meals)")
    print("Excess = Actual Peak Rise minus Expected Rise for same Carbs, Pre-Meal BG, Time & Era")
    print("=" * 92)
    print(summary.to_string())

    # Macro buffering effects (controlling for carbs_g & bg0)
    X_buf = df_m[["carbs_g", "sugar_g", "protein_g", "fat_g", "fiber_g", "bg0", "is_evening", "is_jan26"]].values
    m_buf = Ridge(alpha=10.0).fit(X_buf, df_m["delta_peak"].values)
    print("\nMacro Buffering Effects (per +10g, holding Carbs, Pre-Meal BG & Time constant):")
    for name, coef in zip(["carbs_g", "sugar_g", "protein_g", "fat_g", "fiber_g"], m_buf.coef_[:5]):
        print(f"  {name:10s}: {coef * 10:+.2f} mg/dL per +10g")

    # Plot
    plot_df = summary[summary["n_meals"] >= 2].iloc[::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    cols = ["#f472b6" if v > 0 else "#34d399" for v in plot_df["excess_vs_expected"]]
    ax1.barh(plot_df.index, plot_df["excess_vs_expected"], color=cols, height=0.58)
    ax1.axvline(0, color="#94a3b8", linewidth=1.2)
    for i, (idx, row) in enumerate(plot_df.iterrows()):
        v = row["excess_vs_expected"]
        ax1.text(v + (0.6 if v >= 0 else -0.6), i, f"{v:+.1f} (n={int(row['n_meals'])})",
                 va="center", ha="left" if v >= 0 else "right", fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Excess Glucose Spike vs. Expected (mg/dL)")
    ax1.set_title("Your Personal Sensitivity by Food Type\n(Controlled for Carbs, Starting BG & Time)", fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)

    # Right: Average Peak Rise per Meal Category
    ax2.barh(plot_df.index, plot_df["mean_delta"], color="#38bdf8", height=0.58)
    for i, (idx, row) in enumerate(plot_df.iterrows()):
        ax2.text(row["mean_delta"] + 0.8, i, f"+{row['mean_delta']:.1f} mg/dL ({row['mean_carbs']:.0f}g C)",
                 va="center", fontsize=8.5)
    ax2.set_xlabel("Average Peak Glucose Rise (mg/dL)")
    ax2.set_title("Raw Average Spike & Carb Load by Category", fontweight="bold")
    ax2.set_xlim(0, plot_df["mean_delta"].max() * 1.38)
    ax2.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    out_p = os.path.join(ART_DIR, "personal_diet_sensitivity.png")
    plt.savefig(out_p, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {out_p}")


if __name__ == "__main__":
    main()
