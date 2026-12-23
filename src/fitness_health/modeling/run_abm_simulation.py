#!/usr/bin/env python3
"""90-Day Digital-Twin Agent-Based Model (200 agents across 4 habit strategies) calibrated to health.db causal parameters."""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ART_DIR = get_artifact_dir("modeling", "run_abm_simulation")
os.makedirs(ART_DIR, exist_ok=True)
np.random.seed(42)


class DigitalTwinAgent:
    """Agent with coupled Cardio, Leg-Fatigue, Immune, and Sleep subsystems calibrated to health.db."""

    def __init__(self, strategy: str):
        self.strategy = strategy
        # Starting state = Dec 6, 2026
        self.rhr = 45.0
        self.base_rhr = 40.0
        self.hrv = 129.5
        self.vo2 = 48.2
        self.weight = 184.1
        self.leg_fatigue = 1.0  # post-weekend runs
        self.immune_load = 4.5  # post-vaccine RHR spike (decays ~35%/day)
        self.rec = 54.0
        self.green_days = 0
        self.red_days = 0

    def step(self, day: int):
        # 1. Sleep subsystem (hrs)
        if self.strategy == "A_Alternating_Pro":
            sleep_h = np.random.normal(7.5, 0.45)
            sod_high = np.random.rand() < 0.12
            pro_g = np.random.normal(145, 10)
            kcal_def = -250.0  # mild clean deficit
        elif self.strategy == "B_BackToBack_Sod":
            sleep_h = np.random.normal(6.9, 0.55)
            sod_high = np.random.rand() < 0.55
            pro_g = np.random.normal(100, 15)
            kcal_def = +120.0
        elif self.strategy == "C_Bike_Strength":
            sleep_h = np.random.normal(7.2, 0.45)
            sod_high = np.random.rand() < 0.25
            pro_g = np.random.normal(125, 12)
            kcal_def = -100.0
        else:  # D_Current_Baseline
            sleep_h = np.random.normal(7.1, 0.50)
            sod_high = np.random.rand() < 0.38
            pro_g = np.random.normal(100, 15)
            kcal_def = 0.0

        sleep_h = float(np.clip(sleep_h, 4.8, 9.2))

        # 2. Decision Agent picks today's workout
        dow = day % 7  # 0=Mon .. 6=Sun
        ran = False
        lifted = False
        biked = False
        if self.strategy == "A_Alternating_Pro":
            # Alternate Tue/Thu/Sat runs (only if not Red/high immune), Wed/Fri strength, Mon/Sun walk
            if dow in (1, 3, 5) and self.rec >= 40 and self.immune_load < 2.0:
                ran = True
            elif dow in (2, 4) or (dow in (1, 3, 5) and self.rec < 40):
                lifted = True
        elif self.strategy == "B_BackToBack_Sod":
            # Stack 3 consecutive runs Mon-Wed regardless of Yellow, Thu-Fri lift
            if dow in (0, 1, 2):
                ran = True
            elif dow in (3, 4):
                lifted = True
        elif self.strategy == "C_Bike_Strength":
            if dow in (1, 3, 5):
                biked = True
            elif dow in (2, 4):
                lifted = True
        else:  # D_Current_Baseline (~2 runs/wk, ~1.5 lifts/wk, ~1 bike/wk)
            if dow in (1, 5):
                ran = True
            elif dow in (2, 4):
                lifted = True
            elif dow == 3:
                biked = True

        # 3. Update internal subsystems using estimated causal coefficients
        # Immune decay + occasional random life/illness shock (1.5%/day) + sodium (+0.58 bpm)
        self.immune_load = 0.62 * self.immune_load + (0.58 if sod_high else 0.0)
        if np.random.rand() < 0.015:
            self.immune_load += np.random.uniform(2.5, 4.5)

        # Leg fatigue accumulates on back-to-back runs, decays 45%/day otherwise
        self.leg_fatigue = 0.55 * self.leg_fatigue + (1.4 if ran else (0.3 if biked else 0.1))

        # Chronic base_rhr responds to weekly running/biking load & sleep
        if ran:
            self.base_rhr -= 0.035
            self.vo2 += 0.065 * max(0.3, 1.0 - 0.15 * self.leg_fatigue)
        elif biked:
            self.base_rhr -= 0.015
            self.vo2 += 0.025
        else:
            self.base_rhr += 0.018
            self.vo2 -= 0.018
        self.base_rhr = float(np.clip(self.base_rhr, 36.0, 44.0))
        self.vo2 = float(np.clip(self.vo2, 44.0, 56.0))

        # Acute next-morning RHR & HRV (DML + Bayesian coefficients)
        rhr_shock = (1.65 if ran else 0.0) + (-0.36 if lifted else 0.0) + self.immune_load + np.random.normal(0, 0.9)
        self.rhr = float(np.clip(self.base_rhr + rhr_shock, 34.0, 62.0))

        hrv_delta = (-1.76 if ran else 0.0) + (0.76 if lifted else 0.0) + 1.32 * (sleep_h - 7.1) - 2.2 * max(0, self.immune_load - 1.0) + np.random.normal(0, 4.5)
        self.hrv = float(np.clip(0.65 * self.hrv + 0.35 * (141.5 + hrv_delta), 70.0, 185.0))

        # Recovery score (0-100) from RHR deviation, HRV, sleep, and leg fatigue
        rec_raw = 72.0 - 4.2 * (self.rhr - self.base_rhr) + 0.35 * (self.hrv - 140.0) + 3.0 * (sleep_h - 7.1) - 2.0 * max(0, self.leg_fatigue - 1.5) + np.random.normal(0, 5.5)
        self.rec = float(np.clip(rec_raw, 5.0, 99.0))
        if self.rec >= 67:
            self.green_days += 1
        elif self.rec < 34:
            self.red_days += 1

        # Weight trajectory (protein density -0.34 lbs/wk per +25g + calorie balance)
        pro_eff = -0.34 * ((pro_g - 100.0) / 25.0) / 7.0
        cal_eff = (kcal_def / 3500.0)
        self.weight += pro_eff + cal_eff + np.random.normal(0, 0.12)
        self.weight = float(np.clip(self.weight, 165.0, 205.0))


def simulate():
    strategies = ["A_Alternating_Pro", "B_BackToBack_Sod", "C_Bike_Strength", "D_Current_Baseline"]
    n_agents = 50
    n_days = 90
    trajs = {s: {"vo2": np.zeros((n_agents, n_days)), "wt": np.zeros((n_agents, n_days)), "rhr": np.zeros((n_agents, n_days)), "rec": np.zeros((n_agents, n_days)), "green": [], "red": []} for s in strategies}

    for s in strategies:
        for i in range(n_agents):
            ag = DigitalTwinAgent(s)
            for d in range(n_days):
                ag.step(d)
                trajs[s]["vo2"][i, d] = ag.vo2
                trajs[s]["wt"][i, d] = ag.weight
                trajs[s]["rhr"][i, d] = ag.rhr
                trajs[s]["rec"][i, d] = ag.rec
            trajs[s]["green"].append(100.0 * ag.green_days / n_days)
            trajs[s]["red"].append(ag.red_days)

    summary = {}
    for s in strategies:
        summary[s] = {
            "final_vo2_mean": round(float(trajs[s]["vo2"][:, -1].mean()), 2),
            "final_vo2_sd": round(float(trajs[s]["vo2"][:, -1].std()), 2),
            "final_wt_mean": round(float(trajs[s]["wt"][:, -1].mean()), 2),
            "final_rhr_mean": round(float(trajs[s]["rhr"][:, -1].mean()), 2),
            "green_days_pct": round(float(np.mean(trajs[s]["green"])), 1),
            "avg_red_days_in_90d": round(float(np.mean(trajs[s]["red"])), 2),
        }

    # Charts
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})
    colors = {"A_Alternating_Pro": "#16a34a", "B_BackToBack_Sod": "#dc2626", "C_Bike_Strength": "#0d9488", "D_Current_Baseline": "#2563eb"}
    labels = {"A_Alternating_Pro": "A: Alternating + 145g Pro", "B_BackToBack_Sod": "B: Back-to-Back + >3g Sod", "C_Bike_Strength": "C: Bike + Strength Only", "D_Current_Baseline": "D: Current Baseline"}

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    days = np.arange(1, n_days + 1)
    for s in strategies:
        for ax, key, title in [(axes[0], "vo2", "VO2 Max (90d)"), (axes[1], "wt", "Weight lbs (90d)"), (axes[2], "rhr", "Morning RHR bpm (90d)")]:
            mu = trajs[s][key].mean(axis=0)
            sd = trajs[s][key].std(axis=0)
            ax.plot(days, mu, color=colors[s], linewidth=2, label=labels[s])
            ax.fill_between(days, mu - sd, mu + sd, color=colors[s], alpha=0.14)
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel("Days from Dec 6")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Digital-Twin ABM: 200 Simulated Agents Across 4 Habit Strategies (90 Days)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "abm_90d_trajectories.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8))
    s_names = [labels[s] for s in strategies]
    ax1.barh(s_names[::-1], [summary[s]["green_days_pct"] for s in strategies][::-1], color=[colors[s] for s in strategies][::-1], alpha=0.88)
    ax1.set_xlabel("Green Recovery Days (%)")
    ax1.set_title("90-Day Green Recovery Rate by Strategy", fontweight="bold")

    ax2.scatter([summary[s]["final_wt_mean"] for s in strategies], [summary[s]["final_vo2_mean"] for s in strategies], s=140, c=[colors[s] for s in strategies])
    for s in strategies:
        ax2.annotate(labels[s].split(":")[0], (summary[s]["final_wt_mean"] + 0.12, summary[s]["final_vo2_mean"] + 0.05), fontweight="bold")
    ax2.set_xlabel("Day-90 Weight (lbs)")
    ax2.set_ylabel("Day-90 VO2 Max")
    ax2.set_title("Day-90 Tradeoff: Weight vs. VO2 Max", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "abm_90d_outcomes.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    simulate()
