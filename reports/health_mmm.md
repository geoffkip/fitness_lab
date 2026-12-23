# 📈 Health Marketing Mix Modeling (MMM)

> Geometric adstock carryover, Hill diminishing-returns saturation curves, Ridge vs. Bayesian HalfNormal MAP comparison, and SLSQP optimal weekly training-budget allocation.

- **Updated:** `2026-12-23 05:44 UTC`
- **Modules Succeeded:** `2/3`
- **Interactive HTML Version:** [`health_mmm.html`](health_mmm.html)
- **Companion Notebook:** [`04_health_mmm_and_habit_optimization.ipynb`](../notebooks/04_health_mmm_and_habit_optimization.ipynb)

## Module Execution Summary

| Module | Title | Status | Duration | Charts |
| :--- | :--- | :---: | :---: | :---: |
| `run_bayesian_mmm_comparison` | [Bayesian Non-Negative MMM vs. Ridge MMM](#run-bayesian-mmm-comparison) | `success` | 13.6s | 1 |
| `run_health_mmm` | [Health Marketing Mix Model (Ridge + Hill)](#run-health-mmm) | `success` | 19.1s | 1 |
| `run_pymc_marketing_mmm` | [PyMC-Marketing Full NUTS MCMC MMM](#run-pymc-marketing-mmm) | `skipped` | 0.0s | 0 |

---

## Bayesian Non-Negative MMM vs. Ridge MMM

**Module:** `fitness_health.mmm.run_bayesian_mmm_comparison` | **Status:** `success` | **Duration:** `13.6s`

HalfNormal non-negative MAP estimation with bootstrap credible intervals.

### Key Findings & Metrics

- `WEEKLY VO2 MAX MMM COMPARISON: UNCONSTRAINED RIDGE vs. BAYESIAN NON-NEGATIVE (MERIDIAN/PYMC STYLE)`
- `Ridge MMM (unconstrained) : n=266 | R²=0.368 | MAE=1.793 pts | Baseline=48.34`
- `Bayesian MMM (HalfNormal>=0): n=266 | R²=0.335 | MAE=1.814 pts | Baseline=43.84 | σ=2.22`
- `Channel | Ridge β Ridge C | Bayes β 90% CI Bayes C | α (HL wks) Sat k`
- `running | +3.756 +1.163 | +10.737 [ 3.27, 6.93] +3.406 | 0.92 ( 8.2w) 5.17h`
- `cycling | -2.722 -0.978 | +0.000 [ 0.00, 0.40] +0.000 | 0.73 ( 2.2w) 1.00h`
- `strength | -2.708 -0.841 | +0.000 [ 0.00, 0.23] +0.000 | 0.57 ( 1.3w) 1.20h`
- `walking | +4.584 +0.686 | +6.472 [ 1.64, 4.41] +1.118 | 0.82 ( 3.6w) 1.91h`
- `OPTIMAL 6.0 HR/WK TRAINING MIX: RIDGE vs. BAYESIAN NON-NEGATIVE vs. ACTUAL 2026`
- `Channel | Actual 2026 | Ridge Opt | Bayes Opt | Bayes +0.5h ROI`
- `running | 1.70 h | 2.51 h | 3.70 h | +0.597 pts`
- `cycling | 0.41 h | 0.00 h | 0.00 h | +0.000 pts`
- `strength | 1.62 h | 0.00 h | 0.00 h | +0.000 pts`
- `walking | 1.35 h | 3.49 h | 2.30 h | +0.601 pts`
- `Bayes optimal 6.0h/wk predicted VO2 lift above baseline: +7.90 pts`

### Generated Figures

![bayesian mmm comparison](figures/mmm/run_bayesian_mmm_comparison__bayesian_mmm_comparison.png)

---

## Health Marketing Mix Model (Ridge + Hill)

**Module:** `fitness_health.mmm.run_health_mmm` | **Status:** `success` | **Duration:** `19.1s`

Geometric adstock carryover, Hill diminishing returns, and SLSQP training budget optimizer.

### Key Findings & Metrics

- `1. WEEKLY FITNESS MMM — KPI: GARMIN VO2 MAX (2020–2026)`
- `Observed weeks: 266 | R² = 0.368 | MAE = 1.793 pts | Baseline = 48.34 pts`
- `Channel | Adstock α | Half-Life | Sat k | Beta | Avg Contrib`
- `running | 0.90 | 6.6 wes | 5.37h | +3.756 | +1.163 pts`
- `cycling | 0.85 | 4.3 wes | 0.30h | -2.722 | -0.978 pts`
- `strength | 0.80 | 3.1 wes | 0.67h | -2.708 | -0.841 pts`
- `walking | 0.75 | 2.4 wes | 2.22h | +4.584 | +0.686 pts`
- `season | — | — | — | — | +0.081 pts`
- `2. DAILY RECOVERY MMM — KPI: WHOOP RECOVERY SCORE % (2022–2026)`
- `Observed days: 1527 | R² = 0.082 | MAE = 12.008% | Baseline = 57.77%`
- `running | 0.70 | 1.9 das | 0.40h | +3.442 | +1.402%`
- `cycling | 0.65 | 1.6 das | 0.38h | -0.869 | -0.035%`
- `strength | 0.47 | 0.9 das | 0.46h | +2.005 | +0.371%`
- `walking | 0.55 | 1.2 das | 0.29h | +2.155 | +0.401%`
- `sleep_ex | 0.05 | 0.2 das | 0.59h | +18.449 | +11.370%`
- `season | — | — | — | — | +0.012%`
- `3. TRAINING BUDGET OPTIMIZER (6.0 hrs/week for VO2 Max vs. Actual 2026 Mix)`
- `Actual 2026 avg weekly total: 5.09 hrs/wk`

### Generated Figures

![health mmm suite](figures/mmm/run_health_mmm__health_mmm_suite.png)

---

## PyMC-Marketing Full NUTS MCMC MMM

**Module:** `fitness_health.mmm.run_pymc_marketing_mmm` | **Status:** `skipped` | **Duration:** `0.0s`

Full Bayesian MCMC Marketing Mix Model via PyMC-Marketing.

> **Note:** `Missing optional packages: pymc_marketing, arviz`
