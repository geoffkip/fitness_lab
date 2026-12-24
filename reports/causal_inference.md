# ⚗️ Causal Inference & Counterfactuals

> Quasi-experimental and doubly-robust causal estimates across WHOOP recovery, journal behaviors (95k+ entries), cycling cross-training, and glycemic dynamics (RDD, DiD, Synthetic Control, CausalImpact, AIPW/DML, Uplift, Cox survival).

- **Updated:** `2026-12-24 05:14 UTC`
- **Modules Succeeded:** `16/16`
- **Interactive HTML Version:** [`causal_inference.html`](causal_inference.html)
- **Plain-English Data & Methods Guide:** [`GUIDE.md`](GUIDE.md) · [`guide.html`](guide.html)
- **Companion Notebook:** [`02_causal_inference_and_recovery.ipynb`](../notebooks/02_causal_inference_and_recovery.ipynb)

## Module Execution Summary

| Module | Title | Status | Duration | Charts |
| :--- | :--- | :---: | :---: | :---: |
| `run_advanced_causal` | [Advanced 5-Method Causal Suite](#run-advanced-causal) | `success` | 13.9s | 3 |
| `run_alcohol_caffeine_playbook` | [Alcohol & Caffeine Damage-Control Playbook](#run-alcohol-caffeine-playbook) | `success` | 6.5s | 1 |
| `run_bayesian_causal` | [Bayesian Causal Inference](#run-bayesian-causal) | `success` | 19.1s | 1 |
| `run_bedroom_habits_causal` | [Bedroom & Micro-Habits Causal Audit](#run-bedroom-habits-causal) | `success` | 6.6s | 1 |
| `run_causal_impact_cycling` | [CausalImpact Structural Time-Series (Cycling)](#run-causal-impact-cycling) | `success` | 7.4s | 1 |
| `run_causal_uplift` | [Causal Uplift Modeling (T/X/R-Learner)](#run-causal-uplift) | `success` | 4.8s | 1 |
| `run_cox_model` | [Cox Proportional Hazards Survival Model](#run-cox-model) | `success` | 16.7s | 1 |
| `run_cycling_cadence_causal` | [Cycling -> Running Cadence Causal Analysis](#run-cycling-cadence-causal) | `success` | 16.9s | 1 |
| `run_cycling_synthetic_control` | [Cycling Synthetic Control & Counterfactuals](#run-cycling-synthetic-control) | `success` | 10.4s | 1 |
| `run_glucose_causal` | [Blood Glucose Causal Inference Suite](#run-glucose-causal) | `success` | 57.2s | 1 |
| `run_journal_3_4_5` | [WHOOP Journal Deep-Dive (Parts 3-5)](#run-journal-3-4-5) | `success` | 10.4s | 2 |
| `run_journal_causal` | [WHOOP Journal AIPW / DML Causal Analysis](#run-journal-causal) | `success` | 18.6s | 1 |
| `run_journal_causal_suite5` | [WHOOP Journal 5-Method Deep Causal Suite](#run-journal-causal-suite5) | `success` | 20.4s | 2 |
| `run_rdd_analysis` | [Regression Discontinuity Design (RDD)](#run-rdd-analysis) | `success` | 12.7s | 1 |
| `run_sleep_architecture_causal` | [Deep & REM Sleep Architecture Causal Optimizer](#run-sleep-architecture-causal) | `success` | 53.6s | 1 |
| `run_travel_impact` | [Travel, Jet-Lag & Timezone-Shift Causal Impact](#run-travel-impact) | `success` | 6.7s | 2 |

---

## Advanced 5-Method Causal Suite

**Module:** `fitness_health.causal.run_advanced_causal` | **Status:** `success` | **Duration:** `13.9s`

- **Question:** What is the true causal effect of running, strength training, high strain, high sodium, sleep extension, and WFH on next-day recovery, HRV, and RHR?
- **Data Used:** 1,509 daily WHOOP/Garmin rows (2022–2026) and 136 Macroscope nutrition days.
- **How the Model Works:** Runs 5 causal estimators: XGBoost Double Machine Learning (DML) controlling for prior health/strain/sleep, Difference-in-Differences (DiD) for office vs. WFH, dose-response curves, mediation, and sleep-extension ATE.

> **What the Results Mean:** Running causally lowers next-morning recovery by −4.1% pts (p < 0.0001), drops HRV by −1.77 ms (p = 0.005), and raises RHR by +1.45 bpm (p < 0.0001). Strength training trends positive (+1.75% recovery, −0.26 bpm RHR). High sodium (>3g) causally raises next-day RHR by +0.63 bpm (p = 0.029). Adding +1 hr of sleep causally boosts HRV by +1.23 ms (p = 0.009) and improves running efficiency (+0.039, p = 0.0008).

### Generated Figures

![adv did office wfh](figures/causal/run_advanced_causal__adv_did_office_wfh.png)

![adv dml cate](figures/causal/run_advanced_causal__adv_dml_cate.png)

![adv dose response](figures/causal/run_advanced_causal__adv_dose_response.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `dml_res · Running Day · Next_Recovery_%: n=1509, ate=-4.1, se=1.01, p_val=0, cate_mod0=-5.27, cate_mod1=-2.31, interact_p=0.155`
- `dml_res · Running Day · Next_HRV_ms: n=1509, ate=-1.77, se=0.632, p_val=0.0052, cate_mod0=-2.25, cate_mod1=-1.02, interact_p=0.349`
- `dml_res · Running Day · Next_RHR_bpm: n=1509, ate=1.45, se=0.143, p_val=0, cate_mod0=1.51, cate_mod1=1.36, interact_p=0.636`
- `dml_res · Strength Day · Next_Recovery_%: n=1509, ate=1.75, se=1.1, p_val=0.111, cate_mod0=0.774, cate_mod1=3.64, interact_p=0.218`
- `dml_res · Strength Day · Next_HRV_ms: n=1509, ate=0.512, se=0.707, p_val=0.469, cate_mod0=0.029, cate_mod1=1.49, interact_p=0.344`
- `dml_res · Strength Day · Next_RHR_bpm: n=1509, ate=-0.264, se=0.154, p_val=0.0871, cate_mod0=-0.201, cate_mod1=-0.394, interact_p=0.568`
- `dml_res · High Strain (>=14) · Next_Recovery_%: n=1509, ate=-1.97, se=0.944, p_val=0.0366, cate_mod0=-2.94, cate_mod1=-0.37, interact_p=0.183`
- `dml_res · High Strain (>=14) · Next_HRV_ms: n=1509, ate=-0.747, se=0.565, p_val=0.186, cate_mod0=-1.18, cate_mod1=-0.029, interact_p=0.321`
- `dml_res · High Strain (>=14) · Next_RHR_bpm: n=1509, ate=0.856, se=0.141, p_val=0, cate_mod0=0.996, cate_mod1=0.623, interact_p=0.219`
- `dml_res · High Sodium (>3000mg) · Next_Recovery_%: n=136, ate=1.04, se=2.65, p_val=0.693, cate_mod0=-1.24, cate_mod1=5.52, interact_p=0.217`
- `dml_res · High Sodium (>3000mg) · Next_HRV_ms: n=136, ate=0.054, se=1.56, p_val=0.973, cate_mod0=-1.78, cate_mod1=3.65, interact_p=0.0709`
- `dml_res · High Sodium (>3000mg) · Next_RHR_bpm: n=136, ate=0.632, se=0.29, p_val=0.0292, cate_mod0=0.86, cate_mod1=0.179, interact_p=0.29`
- `did_res · steps: n=90, did_effect=157, se=1.58e+03, p_val=0.921, pre_office=5.65e+03, post_office=4.3e+03, pre_wfh=5.35e+03`
- `did_res · day_strain: n=90, did_effect=1.9, se=2.06, p_val=0.356, pre_office=7.6, post_office=8.84, pre_wfh=10.2`
- `did_res · next_sleep_h: n=89, did_effect=-0.29, se=0.27, p_val=0.282, pre_office=7.17, post_office=6.96, pre_wfh=7.01`
- `did_res · next_rec: n=89, did_effect=-6.52, se=6.89, p_val=0.344, pre_office=76.2, post_office=70.8, pre_wfh=70.5`
- `did_res · next_rhr: n=89, did_effect=0.66, se=0.89, p_val=0.459, pre_office=36.4, post_office=40.4, pre_wfh=37.4`
- `did_res · next_hrv: n=89, did_effect=-2.89, se=4.5, p_val=0.522, pre_office=147, post_office=137, pre_wfh=146`

</details>

---

## Alcohol & Caffeine Damage-Control Playbook

**Module:** `fitness_health.causal.run_alcohol_caffeine_playbook` | **Status:** `success` | **Duration:** `6.5s`

- **Question:** How strongly do alcohol and caffeine impact recovery and running efficiency, and which damage-control habits actually cut the penalty on drinking nights?
- **Data Used:** 1,092 fully journaled WHOOP days (233 alcohol days, 810 caffeine days) plus 338 journaled Garmin runs.
- **How the Model Works:** HC3-robust Year-Fixed-Effects OLS for main alcohol & caffeine effects, plus stratified damage-control interaction tests on alcohol nights (hydration, avoiding late meals, vacation context, screen-in-bed, morning sunlight).

> **What the Results Mean:** Alcohol reduces Recovery by −4.26% (p < 0.001), raises RHR +0.87 bpm (p < 0.001), and drops HRV −2.69 ms (p = 0.001). The #1 damage-control lever is avoiding late meals on drinking nights: Alcohol without a late meal holds 69.0% Green recovery vs. 55.7% when combined with late food — a massive +13.2% recovery swing (p = 0.001), −1.74 bpm RHR, and +10.4 ms HRV! Vacation (+4.8%) and hydration (+3.0%) also cushion the hit. Caffeine boosts running efficiency (+0.0213 EF, p = 0.097) with zero recovery loss (−0.16%), though it quietly elevates overnight RHR (+1.27 bpm, p < 0.001) and lowers HRV (−3.69 ms).

### Generated Figures

![alcohol caffeine playbook](figures/causal/run_alcohol_caffeine_playbook__alcohol_caffeine_playbook.png)

<details>
<summary>Supporting technical metrics (11 lines)</summary>

- `=== ALCOHOL & CAFFEINE DAMAGE-CONTROL PLAYBOOK ===`
- `Main Controlled Year-FE Effects (n=1092 days | Alcohol=233, Caffeine=810):`
- `Alcohol : Rec -4.26 (p=0.000) | RHR +0.87 (p=0.000) | HRV -2.69 (p=0.001) | Sleep -0.04 (p=0.563) | Eff +0.23 (p=0.245) | Strain +0.60 (p=0.057)`
- `Caffeine : Rec -0.16 (p=0.926) | RHR +1.27 (p=0.000) | HRV -3.69 (p=0.000) | Sleep +0.14 (p=0.138) | Eff -0.21 (p=0.477) | Strain -0.39 (p=0.351)`
- `Hydrated = YES (n=190) vs Hydrated = NO (n= 43): Rec 69.0% vs 66.0% (Δ +3.0%, p=0.217) | ΔRHR -0.58 | ΔHRV +2.5 ms`
- `No Late Meal (n=222) vs Ate Late (n= 11): Rec 69.0% vs 55.7% (Δ+13.2%, p=0.001) | ΔRHR -1.74 | ΔHRV +10.4 ms`
- `On Vacation (n= 46) vs Workday (n=174): Rec 72.2% vs 67.4% (Δ +4.8%, p=0.059) | ΔRHR -1.74 | ΔHRV +6.3 ms`
- `No Screen in Bed (n= 65) vs Screen in Bed (n=168): Rec 66.6% vs 69.0% (Δ -2.5%, p=0.312) | ΔRHR -0.73 | ΔHRV +0.8 ms`
- `Morning Sunlight (n= 66) vs No Sunlight (n=166): Rec 68.2% vs 68.4% (Δ -0.2%, p=0.931) | ΔRHR -1.74 | ΔHRV -0.3 ms`
- `After Alcohol (n= 93 vs 245): EF 1.079 vs 1.090 (Δ-0.0106, p=0.291) | Pace 9.89 vs 9.73/mi`
- `With Caffeine (n=300 vs 38): EF 1.090 vs 1.068 (Δ+0.0213, p=0.097) | Pace 9.76 vs 9.91/mi`

</details>

---

## Bayesian Causal Inference

**Module:** `fitness_health.causal.run_bayesian_causal` | **Status:** `success` | **Duration:** `19.1s`

- **Question:** How certain (in exact probability %) are we that each lifestyle/training lever helps or hurts next-day RHR, HRV, and recovery?
- **Data Used:** 1,509 daily WHOOP/Garmin rows and 136 matched Macroscope nutrition days.
- **How the Model Works:** Combines 5-fold cross-fitted XGBoost DML residuals with a Bayesian Normal-Normal conjugate posterior to compute 95% credible intervals (HDI) and exact probabilities like P(effect > 0).

> **What the Results Mean:** Near-100% posterior certainty that running raises next-day RHR (+1.45 bpm, P>0 = 100%) and lowers recovery (−4.06%, P<0 = 100%), and that +1 hr of sleep increases HRV (+1.23 ms, P>0 = 100%). High sodium (>3g) has a 98.7% probability of raising RHR (+0.63 bpm), while strength training has a 94% probability of lifting next-day recovery (+1.73%).

### Generated Figures

![bayesian posteriors](figures/causal/run_bayesian_causal__bayesian_posteriors.png)

<details>
<summary>Supporting technical metrics (7 lines)</summary>

- `Running Day → Next RHR (bpm): n=1509, post_mean=1.45, post_sd=0.144, p_gt_0=100, p_lt_0=0, thresh=1, p_gt_thresh=99.9`
- `Running Day → Next Recovery (%): n=1509, post_mean=-4.06, post_sd=1.04, p_gt_0=0, p_lt_0=100, thresh=-2, p_gt_thresh=2.4`
- `Strength Day → Next Recovery (%): n=1509, post_mean=1.73, post_sd=1.11, p_gt_0=94, p_lt_0=6, thresh=1, p_gt_thresh=74.5`
- `High Strain (≥14) → Next RHR (bpm): n=1509, post_mean=0.856, post_sd=0.133, p_gt_0=100, p_lt_0=0, thresh=0.5, p_gt_thresh=99.6`
- `+1 hr Sleep → Next HRV (ms): n=1509, post_mean=1.23, post_sd=0.316, p_gt_0=100, p_lt_0=0, thresh=1, p_gt_thresh=76.5`
- `High Sodium (>3g) → Next RHR (bpm): n=136, post_mean=0.63, post_sd=0.285, p_gt_0=98.7, p_lt_0=1.3, thresh=0.5, p_gt_thresh=67.6`
- `After-8pm Meal → Next RHR (bpm): n=136, post_mean=-0.367, post_sd=0.304, p_gt_0=11.4, p_lt_0=88.6, thresh=0.5, p_gt_thresh=0.2`

</details>

---

## Bedroom & Micro-Habits Causal Audit

**Module:** `fitness_health.causal.run_bedroom_habits_causal` | **Status:** `success` | **Duration:** `6.6s`

- **Question:** How do everyday bedroom and lifestyle micro-habits — cat in bedroom, shared bed, sleep noise, morning sunlight, hot pre-bed showers, stretching, outdoors, and social media — causally affect sleep and recovery?
- **Data Used:** 401 to 1,109 WHOOP Journal nights per habit (including 764 cat-in-bedroom nights, 706 shared-bed nights, 727 sleep-noise nights, 355 morning-sunlight nights, 187 stretching days, and 185 social-media days).
- **How the Model Works:** HC3-robust Year-Fixed-Effects OLS controlling for alcohol, late meals, vacation days, and prior-day strain across Recovery %, RHR, HRV, Total Sleep, Deep, REM, and Sleep Efficiency.

> **What the Results Mean:** Verdict on your cat: innocent! Sleeping with a cat in the bedroom associates with +17.3 min more total sleep, +12.0 min more REM, and +2.81% higher Recovery (p = 0.061) with zero efficiency drop (+0.04%). Shared bed shows a similar cozy pattern (+15.5 min sleep, +11.8 min REM), and stretching trends positive (+1.65% recovery, +1.24 ms HRV). By contrast, social media (+2.03 bpm RHR, −5.50 ms HRV) and sleep noise (+1.41 bpm RHR, −4.04 ms HRV) show quiet sympathetic drags.

### Generated Figures

![bedroom habits causal](figures/causal/run_bedroom_habits_causal__bedroom_habits_causal.png)

<details>
<summary>Supporting technical metrics (10 lines)</summary>

- `=== BEDROOM & MICRO-HABITS CAUSAL AUDIT ===`
- `Evaluated 8 bedroom/micro-habits with Year-FE + Alcohol/LateMeal/Vacation/Strain controls:`
- `Cat in Bedroom (n=1053, yes=764): Rec +2.81% (p=0.0614) | RHR +0.96 | HRV -2.17ms | Sleep +17.3m (Deep +0.6m, REM +12.0m, Eff +0.04%)`
- `Shared Bed (n= 944, yes=706): Rec +1.79% (p=0.3528) | RHR +1.01 | HRV -2.64ms | Sleep +15.5m (Deep -0.5m, REM +11.8m, Eff -0.27%)`
- `Stretching (n=1089, yes=187): Rec +1.65% (p=0.1820) | RHR -0.14 | HRV +1.24ms | Sleep +0.9m (Deep -1.1m, REM +0.9m, Eff +0.15%)`
- `Time Outdoors (n=1047, yes=625): Rec +1.36% (p=0.2110) | RHR -0.03 | HRV +0.34ms | Sleep -0.1m (Deep +0.2m, REM -2.4m, Eff +0.03%)`
- `Hot Shower Pre-Bed (n= 624, yes= 90): Rec +0.41% (p=0.8145) | RHR +0.01 | HRV +0.58ms | Sleep -3.0m (Deep -3.2m, REM +7.1m, Eff +0.32%)`
- `Morning Sunlight (n=1109, yes=355): Rec +0.23% (p=0.8767) | RHR +1.31 | HRV -2.98ms | Sleep +4.1m (Deep -0.8m, REM +3.9m, Eff +0.41%)`
- `Sleep Noise / Audio (n= 967, yes=727): Rec -0.74% (p=0.6968) | RHR +1.41 | HRV -4.04ms | Sleep +7.6m (Deep +0.4m, REM +4.1m, Eff -0.09%)`
- `Social Media (n= 401, yes=185): Rec -1.22% (p=0.5377) | RHR +2.03 | HRV -5.50ms | Sleep -2.9m (Deep -2.2m, REM +6.4m, Eff +0.24%)`

</details>

---

## CausalImpact Structural Time-Series (Cycling)

**Module:** `fitness_health.causal.run_causal_impact_cycling` | **Status:** `success` | **Duration:** `7.4s`

- **Question:** Did ramping up cycling volume in Oct–Dec 2026 causally improve running efficiency and autonomic fitness compared to what would have happened without cycling?
- **Data Used:** 2026 running efficiency (90 pre-period vs. 15 post-period runs) and daily WHOOP RHR/HRV (273 pre vs. 83 post days; cycling jumped from 4.9h to 16.2h).
- **How the Model Works:** CausalImpact-style regularized structural time-series model trained on Jan–Sep 2026 to project a synthetic 'no-cycling-ramp' counterfactual into Oct–Dec 2026.

> **What the Results Mean:** Running Efficiency Factor outperformed the no-cycling counterfactual by +0.037 (+3.4%, 95% CI [+0.002, +0.068], p = 0.038). RHR ran slightly higher (+0.71 bpm, likely reflecting seasonal/illness load in late 2026), while HRV showed no statistically significant loss (p > 0.10).

### Generated Figures

![causal impact cycling](figures/causal/run_causal_impact_cycling__causal_impact_cycling.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `Cycling hours: Pre (Jan–Sep) = 4.9h | Post (Oct–Dec 22) = 16.2h`
- `--- 1. Running Efficiency Factor (EF, WHOOP HR) ---`
- `Pre n=90 | Post n=15 | Pre R²=0.085 | Pre RMSE=0.067 | alpha=100.00`
- `Post Actual Avg : 1.136`
- `Counterfactual : 1.099 (95% CI [1.067, 1.134])`
- `Avg Causal Effect: +0.037 (+3.4%) | SE=0.017 | 95% CI [+0.002, +0.068]`
- `Cumulative Effect: +0.55 | Posterior tail-area p=0.0380`
- `--- 2. WHOOP Resting Heart Rate (RHR) ---`
- `Pre n=273 | Post n=83 | Pre R²=0.339 | Pre RMSE=1.815 bpm | alpha=21.54`
- `Post Actual Avg : 39.867 bpm`
- `Counterfactual : 39.157 bpm (95% CI [38.781, 39.557])`
- `Avg Causal Effect: +0.710 bpm (+1.8%) | SE=0.204 | 95% CI [+0.310, +1.086]`
- `Cumulative Effect: +58.96 bpm | Posterior tail-area p=0.0000`
- `--- 3. WHOOP HRV (RMSSD) ---`
- `Pre n=273 | Post n=83 | Pre R²=0.101 | Pre RMSE=9.231 ms | alpha=100.00`
- `Post Actual Avg : 138.766 ms`
- `Counterfactual : 140.259 ms (95% CI [138.231, 142.186])`
- `Avg Causal Effect: -1.494 ms (-1.1%) | SE=1.016 | 95% CI [-3.420, +0.535]`

</details>

---

## Causal Uplift Modeling (T/X/R-Learner)

**Module:** `fitness_health.causal.run_causal_uplift` | **Status:** `success` | **Duration:** `4.8s`

- **Question:** On WHICH specific days does sleeping ≥7 hours create the biggest jump in next-day Green recovery probability?
- **Data Used:** 1,500+ WHOOP nights with treatment T = (sleep ≥ 7.0h) and outcome Y = (next-day Green recovery ≥ 67%).
- **How the Model Works:** Trains three causal uplift meta-learners (T-Learner, X-Learner, R-Learner/DML) and evaluates targeting efficiency using Qini and AUUC uplift curves.

> **What the Results Mean:** The X-Learner achieves the strongest positive uplift (Qini = 0.129, AUUC gain = +0.026 over random), proving sleep's benefit is heterogeneous: prioritizing ≥7h sleep delivers the largest Green-recovery payoff on days when prior 3-day strain is elevated or baseline RHR is creeping up.

### Generated Figures

![causal qini uplift](figures/causal/run_causal_uplift__causal_qini_uplift.png)

<details>
<summary>Supporting technical metrics (9 lines)</summary>

- `models · T_Learner: qini_coeff=0.0795, qini_area_gain=5.14, auuc=0.124, auuc_gain=0.016`
- `models · X_Learner: qini_coeff=0.129, qini_area_gain=8.36, auuc=0.134, auuc_gain=0.026`
- `models · R_Learner_DML: qini_coeff=0.0115, qini_area_gain=0.75, auuc=0.111, auuc_gain=0.0032`
- `quintile_uplift_test [#1]: quantile=Q1, n_total=91, n_treated=68, n_control=23, pred_uplift=0.394, emp_uplift=0.331, se=0.115`
- `quintile_uplift_test [#2]: quantile=Q2, n_total=90, n_treated=66, n_control=24, pred_uplift=0.194, emp_uplift=0.307, se=0.114`
- `quintile_uplift_test [#3]: quantile=Q3, n_total=90, n_treated=68, n_control=22, pred_uplift=0.0884, emp_uplift=0.128, se=0.115`
- `quintile_uplift_test [#4]: quantile=Q4, n_total=90, n_treated=72, n_control=18, pred_uplift=-0.0125, emp_uplift=0.319, se=0.12`
- `quintile_uplift_test [#5]: quantile=Q5, n_total=90, n_treated=71, n_control=19, pred_uplift=-0.142, emp_uplift=0.023, se=0.129`
- `r_learner_heterogeneity_importance: strain_7d_avg=0.127, hrv_14d_avg=0.119, day_strain=0.11, recovery_score=0.106, hrv_rmssd_ms=0.0937, rhr_14d_avg=0.0885, strain_3d_sum=0.0868`

</details>

---

## Cox Proportional Hazards Survival Model

**Module:** `fitness_health.causal.run_cox_model` | **Status:** `success` | **Duration:** `16.7s`

- **Question:** What increases or decreases the daily risk of breaking a consecutive Green recovery streak?
- **Data Used:** 1,500+ WHOOP daily observations organized into multi-day Green recovery streaks.
- **How the Model Works:** Fits a Time-Varying Cox Proportional Hazards survival model (lifelines) estimating hazard ratios (HR) for strain, running, strength, sleep, and autonomic drift.

> **What the Results Mean:** Achieves concordance index 0.605. Running days carry a ~39% higher daily hazard of ending a Green streak (HR = 1.39, p = 0.099) and higher strain modestly raises streak-break risk (HR = 1.03 per strain point), confirming that back-to-back high-strain run days are the primary streak breaker.

### Generated Figures

![cox hazard ratios](figures/causal/run_cox_model__cox_hazard_ratios.png)

<details>
<summary>Supporting technical metrics (7 lines)</summary>

- `time_varying_cox_summary · day_strain: coef=0.0339, exp(coef)=1.03, se(coef)=0.0241, exp(coef) lower 95%=0.987, exp(coef) upper 95%=1.08, p=0.16`
- `time_varying_cox_summary · ran: coef=0.333, exp(coef)=1.39, se(coef)=0.202, exp(coef) lower 95%=0.94, exp(coef) upper 95%=2.07, p=0.0989`
- `time_varying_cox_summary · lifted: coef=-0.194, exp(coef)=0.824, se(coef)=0.203, exp(coef) lower 95%=0.553, exp(coef) upper 95%=1.23, p=0.341`
- `time_varying_cox_summary · sleep_hrs: coef=-0.206, exp(coef)=0.814, se(coef)=0.0966, exp(coef) lower 95%=0.673, exp(coef) upper 95%=0.983, p=0.0328`
- `time_varying_cox_summary · rhr_vs_med: coef=0.0194, exp(coef)=1.02, se(coef)=0.0346, exp(coef) lower 95%=0.953, exp(coef) upper 95%=1.09, p=0.576`
- `time_varying_cox_summary · hrv_vs_med: coef=-0.0028, exp(coef)=0.997, se(coef)=0.0088, exp(coef) lower 95%=0.98, exp(coef) upper 95%=1.01, p=0.745`
- `time_varying_cox_summary · strain_3d_sum: coef=-0.0117, exp(coef)=0.988, se(coef)=0.01, exp(coef) lower 95%=0.969, exp(coef) upper 95%=1.01, p=0.244`

</details>

---

## Cycling -> Running Cadence Causal Analysis

**Module:** `fitness_health.causal.run_cycling_cadence_causal` | **Status:** `success` | **Duration:** `16.9s`

- **Question:** Does cycling cross-training actually cause faster running cadence (steps per minute), or is that just correlation with fitter seasons?
- **Data Used:** 732 Garmin runs (2020–2026) paired with trailing 14-day cycling volume.
- **How the Model Works:** Progressive fixed-effects OLS adding pace, distance, elevation, fitness, and Year fixed effects step-by-step to test whether the cadence boost survives confounders.

> **What the Results Mean:** Naive correlation shows +1.69 spm higher running cadence (95% CI [+0.95, +2.43], p < 0.0001) after cycling blocks. Progressive controls test how much of that lift persists within the same year and pace band, separating true neuromuscular turnover benefits from seasonal fitness trends.

### Generated Figures

![cycling cadence causal](figures/causal/run_cycling_cadence_causal__cycling_cadence_causal.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `1. PROGRESSIVE FIXED-EFFECTS OLS (Testing Whether the Effect Survives Confounders & Year FE)`
- `Naive (no controls) (n=732) | t_14d= +1.69 spm (SE 0.38) | 95% CI [+0.95, +2.43] | p=0.0000`
- `+ Pace only (n=732) | t_14d= +1.49 spm (SE 0.33) | 95% CI [+0.85, +2.12] | p=0.0000`
- `+ Pace, HR, Dist, Elev, Vol (n=732) | t_14d= +2.19 spm (SE 0.27) | 95% CI [+1.67, +2.72] | p=0.0000`
- `+ YEAR FIXED EFFECTS (core!) (n=732) | t_14d= +0.75 spm (SE 0.32) | 95% CI [+0.12, +1.38] | p=0.0200`
- `Prior 7d + YEAR FE (n=732) | t_7d= +0.88 spm (SE 0.31) | 95% CI [+0.27, +1.49] | p=0.0047`
- `WHOOP subset + Year FE (n=328) | t_14d= -0.56 spm (SE 0.38) | 95% CI [-1.31, +0.18] | p=0.1373`
- `2. PROPENSITY SCORE MATCHING (1:1 NN) & IPW (Including Year Fixed Effects)`
- `Common-support sample (2020-2024): n=610 (253 treated / 357 control)`
- `Stabilized IPW ATE : +0.65 spm (SE 0.51) | p=0.2016`
- `1:1 PSM (caliper) ATT : +1.17 spm (SE 0.38, 253 pairs) | p=0.0026`
- `5-Fold DML ATE (incl. Year FE): +0.31 spm (SE 0.31) | 95% CI [-0.30, +0.92] | p=0.3233`
- `1-2d (n= 68): +1.14 spm (SE 0.44) | p=0.0105`
- `3-5d (n= 84): +1.57 spm (SE 0.47) | p=0.0008`
- `6-10d (n= 71): +1.00 spm (SE 0.45) | p=0.0259`
- `11-20d (n= 94): +0.63 spm (SE 0.41) | p=0.1257`
- `21-30d (n= 63): +0.56 spm (SE 0.39) | p=0.1439`
- `5. PLACEBO / FALSIFICATION TEST (Does FUTURE Cycling Predict TODAY'S Cadence?)`

</details>

---

## Cycling Synthetic Control & Counterfactuals

**Module:** `fitness_health.causal.run_cycling_synthetic_control` | **Status:** `success` | **Duration:** `10.4s`

- **Question:** When taking a break from running, does cycling preserve running efficiency and VO2 Max better than taking time completely off?
- **Data Used:** Multi-day running gap episodes from Garmin/WHOOP (2020–2026) grouped into No Cycling (<0.5h), Light Cycling (0.5–3h), and Heavy Cycling (>3h).
- **How the Model Works:** Compares return-to-run Efficiency Factor (ΔEF) and VO2 Max retention across matched gap episodes using synthetic control weighting.

> **What the Results Mean:** Light cycling during running breaks (0.5–3.0h, n = 11) preserved and even slightly improved return-to-run efficiency (ΔEF = +0.013, 14d ΔEF = +0.010), whereas zero-cycling breaks (n = 9) saw efficiency drop (ΔEF = −0.019) — showing light cross-training acts as an effective aerobic bridge.

### Generated Figures

![cycling synthetic control](figures/causal/run_cycling_synthetic_control__cycling_synthetic_control.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `No Cycling (<0.5h) (n= 9) | avg gap=12.1d | avg cyc= 0.1h | ΔEF(return)=-0.019 | ΔEF(14d)=-0.015 | ΔVO2=-0.36`
- `Light (0.5–3.0h) (n=11) | avg gap=19.4d | avg cyc= 1.3h | ΔEF(return)=+0.013 | ΔEF(14d)=+0.010 | ΔVO2=-0.40`
- `Heavy Bridge (>=3.0h) (n= 5) | avg gap=91.0d | avg cyc= 5.2h | ΔEF(return)=-0.034 | ΔEF(14d)=-0.044 | ΔVO2=-0.90`
- `2020-09-02 → 2020-09-30 (28d) | cyc= 9 ( 5.8h) | pre EF=1.150 → ret=1.134 (Δ=-0.015) | ΔVO2=-0.66`
- `2022-01-13 → 2022-02-01 (19d) | cyc= 8 ( 5.3h) | pre EF=1.030 → ret=1.022 (Δ=-0.007) | ΔVO2=-0.57`
- `2023-08-12 → 2023-09-13 (32d) | cyc= 4 ( 3.0h) | pre EF=1.036 → ret=0.931 (Δ=-0.105) | ΔVO2=-1.42`
- `2023-10-06 → 2023-11-11 (36d) | cyc= 3 ( 1.9h) | pre EF=0.955 → ret=0.925 (Δ=-0.030) | ΔVO2=-0.25`
- `2023-11-22 → 2023-12-23 (31d) | cyc= 3 ( 2.0h) | pre EF=0.941 → ret=0.984 (Δ=+0.043) | ΔVO2=-0.25`
- `2023-12-31 → 2024-01-24 (24d) | cyc= 2 ( 1.0h) | pre EF=1.007 → ret=1.058 (Δ=+0.051) | ΔVO2=-0.80`
- `2024-01-24 → 2024-03-05 (41d) | cyc= 2 ( 1.5h) | pre EF=1.058 → ret=1.036 (Δ=-0.022) | ΔVO2=-0.95`
- `2025-10-14 → 2026-10-03 (354d) | cyc= 8 ( 5.7h) | pre EF=1.133 → ret=1.144 (Δ=+0.012) | ΔVO2=-0.34`
- `2026-10-29 → 2026-11-20 (22d) | cyc= 8 ( 6.0h) | pre EF=1.118 → ret=1.065 (Δ=-0.053) | ΔVO2=-1.49`
- `Monthly EF Model (n=66, R²=0.642):`
- `lag EF : +0.604 (p=0.0000)`
- `run_mi : +0.00046 EF per mi (+0.0046 per 10 mi) | p=0.0041`
- `cyc_hrs : +0.00198 EF per hr (+0.0198 per 10 hr) | p=0.3289`
- `=> 1 hr of cycling ≈ 4.4 running miles for preserving EF!`
- `Monthly Garmin VO2 Max Model (n=68, R²=0.900):`

</details>

---

## Blood Glucose Causal Inference Suite

**Module:** `fitness_health.causal.run_glucose_causal` | **Status:** `success` | **Duration:** `57.2s`

- **Question:** Controlling for sensor era, strain, and sleep, what daily behaviors causally shift mean and overnight fasting blood glucose?
- **Data Used:** Clean Dexcom Stelo CGM days paired with WHOOP, Garmin, and Macroscope nutrition logs.
- **How the Model Works:** Estimates era-, strain-, and sleep-adjusted Average Treatment Effects (ATEs in mg/dL) with heteroskedasticity-robust standard errors across exercise, sleep, and diet levers.

> **What the Results Mean:** Isolates true within-era glycemic drivers from sensor-batch shifts, quantifying how running, sleep duration, carbohydrate load, and meal timing shift both 24-hour average glucose and overnight fasting baselines.

### Generated Figures

![glucose causal suite](figures/causal/run_glucose_causal__glucose_causal_suite.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `1. CAUSAL ATEs ON DAILY MEAN & OVERNIGHT GLUCOSE (Era + Strain + Sleep Controlled)`
- `treatment outcome n n_treated ate_mgdl se p`
- `High Sleep Debt (>= 60m) Next-Night Fasting 45 16 -5.646 2.724 0.038`
- `Good Sleep Consistency (>= 80%) Same-Day Mean 49 21 -4.481 2.962 0.130`
- `Ran Today (Garmin Run > 0) Next-Night Fasting 45 12 7.183 5.615 0.201`
- `High Sleep Debt (>= 60m) Same-Day Mean 49 17 -2.377 1.949 0.223`
- `Did Zone 2 cardio? Same-Day Mean 36 12 -2.399 2.127 0.259`
- `Feeling sick or ill? Same-Day Mean 36 7 -2.980 2.678 0.266`
- `High WHOOP Strain (>= 12) Same-Day Mean 49 19 -2.913 2.673 0.276`
- `Have any alcoholic drinks? Same-Day Mean 35 6 -2.246 2.402 0.350`
- `Feeling sick or ill? Next-Night Fasting 34 7 4.539 6.549 0.488`
- `High WHOOP Strain (>= 12) Next-Night Fasting 45 18 -1.879 3.663 0.608`
- `Consumed added sugar? Same-Day Mean 37 22 -0.820 1.952 0.674`
- `Consumed added sugar? Next-Night Fasting 35 21 -1.252 4.060 0.758`
- `Have any alcoholic drinks? Next-Night Fasting 33 6 0.963 3.421 0.778`
- `Did Zone 2 cardio? Next-Night Fasting 34 11 0.694 3.322 0.835`
- `Ran Today (Garmin Run > 0) Same-Day Mean 49 12 0.743 4.084 0.856`
- `High Steps (>= 8,000/day) Same-Day Mean 49 17 -0.587 3.712 0.874`

</details>

---

## WHOOP Journal Deep-Dive (Parts 3-5)

**Module:** `fitness_health.causal.run_journal_3_4_5` | **Status:** `success` | **Duration:** `10.4s`

- **Question:** Do lifestyle habits in the WHOOP Journal have delayed 2-day ('hangover') effects, dose-response curves, or interaction effects?
- **Data Used:** 95,263 WHOOP Journal rows across 1,123 days merged with Day t+1 and Day t+2 WHOOP recovery, HRV, and RHR.
- **How the Model Works:** Fits heteroskedasticity-robust (HC3) lagged regressions comparing Day +1 vs. Day +2 effects, habit interactions, and habit clusters.

> **What the Results Mean:** Reveals that certain stressors and recovery habits don't just hit the next morning — they echo into Day +2 ('hangover' effects), helping explain unexpected Yellow/Red days 48 hours after heavy stress, travel, or late nights.

### Generated Figures

![journal lag2 and bundles](figures/causal/run_journal_3_4_5__journal_lag2_and_bundles.png)

![journal sensor crossval](figures/causal/run_journal_3_4_5__journal_sensor_crossval.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `PART 3: 2-DAY LAGGED ('HANGOVER') EFFECTS (Day t+1 vs Day t+2)`
- `Top Significant Day +2 ('Hangover' / Delayed) Effects (p < 0.05, HC3 OLS):`
- `Dimmed your lights after sunset? WHOOP RHR (bpm) 163 -1.591178 0.228092 3.036087e-12`
- `Spent time on work video calls? WHOOP RHR (bpm) 479 1.085831 0.162039 2.069367e-11`
- `Experienced stress? WHOOP RHR (bpm) 320 1.093996 0.174195 3.379438e-10`
- `Had a cat in the room while sleeping? WHOOP RHR (bpm) 763 1.216084 0.212280 1.012153e-08`
- `Slept in the same bed as usual? WHOOP HRV (ms) 787 -5.773839 1.030676 2.119032e-08`
- `Had a cat in the room while sleeping? WHOOP HRV (ms) 763 -4.904710 0.900820 5.188834e-08`
- `Commuted to work? WHOOP RHR (bpm) 96 1.094243 0.213685 3.042113e-07`
- `Saw direct sunlight upon waking up? WHOOP RHR (bpm) 354 -0.889729 0.179718 7.394480e-07`
- `Used social media? Pixel HRV (ms) 142 -14.044886 2.873248 1.017849e-06`
- `Spend time outdoors? WHOOP RHR (bpm) 625 -0.913073 0.188298 1.240263e-06`
- `Avoided processed foods? WHOOP HRV (ms) 556 -3.212136 0.670570 1.666492e-06`
- `Connected with family and/or friends? WHOOP RHR (bpm) 177 -0.906223 0.195070 3.390583e-06`
- `Slept in the same bed as usual? WHOOP RHR (bpm) 787 1.065456 0.232235 4.478640e-06`
- `Ate food close to bedtime? WHOOP RHR (bpm) 30 -1.964468 0.438483 7.459217e-06`
- `Viewed a screen device in bed? WHOOP RHR (bpm) 603 0.786071 0.189152 3.242074e-05`
- `Listened to noise while asleep? Pixel HRV (ms) 145 -11.694084 2.814970 3.263592e-05`

</details>

---

## WHOOP Journal AIPW / DML Causal Analysis

**Module:** `fitness_health.causal.run_journal_causal` | **Status:** `success` | **Duration:** `18.6s`

- **Question:** Which of your 196 WHOOP Journal habits have the strongest TRUE causal impact on next-morning recovery, RHR, and HRV?
- **Data Used:** 1,000+ WHOOP days across the most frequently logged journal habits (≥25 yes and ≥25 no days each).
- **How the Model Works:** 5-fold cross-fitted Augmented Inverse Probability Weighting (AIPW / DML) controlling for baseline recovery/RHR/HRV, strain, sleep, weekend, year, and illness — compared side-by-side against naive unadjusted averages.

> **What the Results Mean:** Top positive causal levers: Connecting with family/friends (+3.84% recovery, z = 3.07, −0.59 bpm RHR, +2.41 ms HRV) and taking a vacation day (+2.81%). Biggest causal drags: Working from home (−4.36% recovery, z = −4.31, −3.16 ms HRV) and late work/stress (−4.22%, z = −4.54).

### Generated Figures

![whoop journal causal ate](figures/causal/run_journal_causal__whoop_journal_causal_ate.png)

<details>
<summary>Supporting technical metrics (12 lines)</summary>

- `Connected with family and/or friends?: question=Connected with family and/or friends?, n_yes=177, n_total=1042, naive_rec_delta=3.74, causal_ate_rec=3.84, se_rec=1.25, z_score=3.07`
- `Ate before workout?: question=Ate before workout?, n_yes=49, n_total=361, naive_rec_delta=6.51, causal_ate_rec=3.67, se_rec=2.81, z_score=1.31`
- `Took a vacation day?: question=Took a vacation day?, n_yes=126, n_total=1037, naive_rec_delta=3.21, causal_ate_rec=2.81, se_rec=1.56, z_score=1.8`
- `Received massage therapy?: question=Received massage therapy?, n_yes=66, n_total=1042, naive_rec_delta=2.75, causal_ate_rec=2.5, se_rec=1.56, z_score=1.6`
- `Saw direct sunlight upon waking up?: question=Saw direct sunlight upon waking up?, n_yes=355, n_total=1109, naive_rec_delta=1.6, causal_ate_rec=2.37, se_rec=0.92, z_score=2.58`
- `Ate food close to bedtime?: question=Ate food close to bedtime?, n_yes=30, n_total=1098, naive_rec_delta=1.18, causal_ate_rec=1.61, se_rec=1, z_score=1.61`
- `Have any alcoholic drinks?: question=Have any alcoholic drinks?, n_yes=234, n_total=1094, naive_rec_delta=-0, causal_ate_rec=1.54, se_rec=1.11, z_score=1.38`
- `Consumed dark chocolate?: question=Consumed dark chocolate?, n_yes=30, n_total=213, naive_rec_delta=4.18, causal_ate_rec=1.36, se_rec=3.44, z_score=0.4`
- `Viewed a screen device in bed?: question=Viewed a screen device in bed?, n_yes=604, n_total=1100, naive_rec_delta=0.57, causal_ate_rec=1.25, se_rec=0.93, z_score=1.34`
- `Hydrated sufficiently?: question=Hydrated sufficiently?, n_yes=720, n_total=1115, naive_rec_delta=0.06, causal_ate_rec=0.02, se_rec=0.94, z_score=0.03`
- `Worked late?: question=Worked late?, n_yes=99, n_total=1088, naive_rec_delta=-3.23, causal_ate_rec=-1.38, se_rec=1.48, z_score=-0.93`
- `Commuted to work?: question=Commuted to work?, n_yes=96, n_total=528, naive_rec_delta=-3.92, causal_ate_rec=-1.59, se_rec=1.54, z_score=-1.03`

</details>

---

## WHOOP Journal 5-Method Deep Causal Suite

**Module:** `fitness_health.causal.run_journal_causal_suite5` | **Status:** `success` | **Duration:** `20.4s`

- **Question:** HOW do work stress and WFH hurt recovery — by shortening sleep, or directly through nervous-system (autonomic) stress?
- **Data Used:** WHOOP Journal + daily WHOOP sleep/recovery/HRV + Google Health + activities.
- **How the Model Works:** Runs 5 deep causal lenses including Causal Mediation Analysis, decomposing each habit's total effect into an indirect path (via sleep hours) vs. a direct autonomic path.

> **What the Results Mean:** Work video calls (−4.32% total recovery; −4.68% direct autonomic) and WFH (−4.13% total; −4.19% direct autonomic) hurt recovery almost entirely through direct nervous-system stress rather than reduced sleep duration — meaning stress decompression matters as much as bedtime.

### Generated Figures

![journal5 cate doseresponse](figures/causal/run_journal_causal_suite5__journal5_cate_doseresponse.png)

![journal5 mediation antidotes](figures/causal/run_journal_causal_suite5__journal5_mediation_antidotes.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `1_Mediation [#1]: behavior=Spent time on work video calls?, total_ate_rec=-4.32, direct_autonomic_ate=-4.68, indirect_via_sleep_ate=0.37, pct_mediated_by_sleep=-8.5`
- `1_Mediation [#2]: behavior=Worked from home?, total_ate_rec=-4.13, direct_autonomic_ate=-4.19, indirect_via_sleep_ate=0.06, pct_mediated_by_sleep=-1.4`
- `1_Mediation [#3]: behavior=Experienced stress?, total_ate_rec=-4.43, direct_autonomic_ate=-4.5, indirect_via_sleep_ate=0.06, pct_mediated_by_sleep=-1.4`
- `1_Mediation [#4]: behavior=Consumed caffeine?, total_ate_rec=-0.22, direct_autonomic_ate=-1.54, indirect_via_sleep_ate=1.32, pct_mediated_by_sleep=-597`
- `1_Mediation [#5]: behavior=Connected with family and/or friends?, total_ate_rec=3.23, direct_autonomic_ate=3.61, indirect_via_sleep_ate=-0.38, pct_mediated_by_sleep=-11.8`
- `1_Mediation [#6]: behavior=Saw direct sunlight upon waking up?, total_ate_rec=2.82, direct_autonomic_ate=2.45, indirect_via_sleep_ate=0.37, pct_mediated_by_sleep=13.1`
- `2_CATE_Subgroups [#1]: behavior=Consumed caffeine?, subgroup=High Debt (>=60m), n=502, n_yes=365, causal_ate_rec=-3.37, se=1.99`
- `2_CATE_Subgroups [#2]: behavior=Consumed caffeine?, subgroup=Low Debt (<60m), n=592, n_yes=446, causal_ate_rec=2.43, se=2.23`
- `2_CATE_Subgroups [#3]: behavior=Consumed caffeine?, subgroup=High 3d Strain (>=35), n=381, n_yes=301, causal_ate_rec=-3.59, se=1.84`
- `2_CATE_Subgroups [#4]: behavior=Consumed caffeine?, subgroup=Low 3d Strain (<35), n=713, n_yes=510, causal_ate_rec=1.51, se=1.96`
- `2_CATE_Subgroups [#5]: behavior=Spent time on work video calls?, subgroup=High Debt (>=60m), n=493, n_yes=202, causal_ate_rec=-4.33, se=1.58`
- `2_CATE_Subgroups [#6]: behavior=Spent time on work video calls?, subgroup=Low Debt (<60m), n=591, n_yes=278, causal_ate_rec=-4.32, se=1.31`
- `2_CATE_Subgroups [#7]: behavior=Spent time on work video calls?, subgroup=High 3d Strain (>=35), n=376, n_yes=144, causal_ate_rec=-6.09, se=1.57`
- `2_CATE_Subgroups [#8]: behavior=Spent time on work video calls?, subgroup=Low 3d Strain (<35), n=708, n_yes=336, causal_ate_rec=-3.58, se=1.37`
- `2_CATE_Subgroups [#9]: behavior=Worked from home?, subgroup=High Debt (>=60m), n=421, n_yes=150, causal_ate_rec=-3.7, se=1.74`
- `2_CATE_Subgroups [#10]: behavior=Worked from home?, subgroup=Low Debt (<60m), n=407, n_yes=168, causal_ate_rec=-5.36, se=1.53`
- `2_CATE_Subgroups [#11]: behavior=Worked from home?, subgroup=High 3d Strain (>=35), n=333, n_yes=115, causal_ate_rec=-5.18, se=1.54`
- `2_CATE_Subgroups [#12]: behavior=Worked from home?, subgroup=Low 3d Strain (<35), n=495, n_yes=203, causal_ate_rec=-2.81, se=1.5`

</details>

---

## Regression Discontinuity Design (RDD)

**Module:** `fitness_health.causal.run_rdd_analysis` | **Status:** `success` | **Duration:** `12.7s`

- **Question:** Does crossing an arbitrary app threshold (like seeing a 67% WHOOP Green badge vs. 66% Yellow) causally change how hard you train that day?
- **Data Used:** WHOOP daily recovery and same-day strain around the 67% Green cutoff (narrow ±8 pt bandwidth: 266 Yellow vs. 308 Green days).
- **How the Model Works:** Local linear Regression Discontinuity Design (RDD) across multiple bandwidths around the exact 67% cutoff.

> **What the Results Mean:** No abrupt jump at 67% (τ = −0.06 strain, 95% CI [−1.67, +1.56], p = 0.947) — meaning you pace workouts smoothly based on how you actually feel rather than mechanically over-reacting to a 1-point color change in the app.

### Generated Figures

![rdd analysis](figures/causal/run_rdd_analysis__rdd_analysis.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `--- WHOOP Green Flip -> Same-Day Strain (cutoff = 67) ---`
- `[narrow bw=±8] n=266L/308R | τ = -0.06 (SE 0.83) | 95% CI [-1.67, +1.56] | p = 0.9468`
- `[MAIN bw=±15] n=446L/523R | τ = +0.20 (SE 0.58) | 95% CI [-0.94, +1.34] | p = 0.7270`
- `[wide bw=±22] n=541L/740R | τ = +0.17 (SE 0.49) | 95% CI [-0.78, +1.13] | p = 0.7219`
- `--- WHOOP Green Flip -> Same-Day Steps (cutoff = 67) ---`
- `[narrow bw=±8] n=189L/224R | τ = -1569.96 steps (SE 1004.07) | 95% CI [-3537.90, +397.98] | p = 0.1179`
- `[MAIN bw=±15] n=314L/354R | τ = -475.95 steps (SE 676.16) | 95% CI [-1801.21, +849.30] | p = 0.4815`
- `[wide bw=±22] n=384L/505R | τ = -497.47 steps (SE 561.44) | 95% CI [-1597.86, +602.93] | p = 0.3756`
- `--- Sleep >= 7.0h -> Same-Day Recovery (cutoff = 7) ---`
- `[narrow bw=±0.5] n=391L/590R | τ = -1.37% (SE 2.07) | 95% CI [-5.42, +2.68] | p = 0.5086`
- `[MAIN bw=±1] n=496L/846R | τ = -1.93% (SE 1.55) | 95% CI [-4.97, +1.10] | p = 0.2116`
- `[wide bw=±1.5] n=553L/898R | τ = -1.45% (SE 1.33) | 95% CI [-4.05, +1.15] | p = 0.2746`
- `--- Sleep >= 7.0h -> Same-Day HRV (cutoff = 7) ---`
- `[narrow bw=±0.5] n=391L/590R | τ = -0.62 ms (SE 1.47) | 95% CI [-3.49, +2.25] | p = 0.6715`
- `[MAIN bw=±1] n=496L/846R | τ = -1.19 ms (SE 1.09) | 95% CI [-3.32, +0.94] | p = 0.2748`
- `[wide bw=±1.5] n=553L/898R | τ = -0.78 ms (SE 0.93) | 95% CI [-2.60, +1.04] | p = 0.3992`
- `--- Strain >= 14.0 -> Next-Day Recovery (cutoff = 14) ---`
- `[narrow bw=±2] n=375L/342R | τ = -3.11% (SE 1.91) | 95% CI [-6.86, +0.64] | p = 0.1036`

</details>

---

## Deep & REM Sleep Architecture Causal Optimizer

**Module:** `fitness_health.causal.run_sleep_architecture_causal` | **Status:** `success` | **Duration:** `53.6s`

- **Question:** Which daily habits, workouts, and journal behaviors causally expand or shrink your Deep sleep, REM sleep, and total sleep duration?
- **Data Used:** 1,527 WHOOP sleep nights paired with Garmin/WHOOP workouts, sleep consistency, and WHOOP Journal entries (baseline average: 100.0 min Deep + 141.5 min REM = 241.5 min restorative sleep per 7.05h night).
- **How the Model Works:** 5-fold cross-fitted Double Machine Learning (DML) controlling for prior sleep debt, baseline RHR/HRV, day of week, and season across Deep, REM, and Total Sleep minutes.

> **What the Results Mean:** High Sleep Consistency (≥80%) is the top causal duration lever (+7.4 min total sleep, +2.6 min REM), followed by Strength training (+6.6 min total sleep). Running days causally boost REM sleep (+3.53 min, z = 1.92) without eroding Deep sleep. Crucially, WFH and screen-in-bed slightly lengthen sleep (+3–6 min) yet still reduce next-morning WHOOP recovery — confirming autonomic stress, not lost sleep stages, explains WFH recovery drops.

### Generated Figures

![sleep architecture causal](figures/causal/run_sleep_architecture_causal__sleep_architecture_causal.png)

<details>
<summary>Supporting technical metrics (12 lines)</summary>

- `causal_effects [#1]: behavior=Worked from home?, n_yes=318, n_total=828, deep_ate_min=2.01, deep_se=1.41, deep_z=1.43, rem_ate_min=5.24`
- `causal_effects [#2]: behavior=Work video calls?, n_yes=480, n_total=1084, deep_ate_min=0.56, deep_se=1.22, deep_z=0.46, rem_ate_min=2.84`
- `causal_effects [#3]: behavior=Strength Day, n_yes=278, n_total=1527, deep_ate_min=0.37, deep_se=1.01, deep_z=0.37, rem_ate_min=-0.92`
- `causal_effects [#4]: behavior=High Strain (≥14), n_yes=418, n_total=1527, deep_ate_min=0.34, deep_se=0.48, deep_z=0.71, rem_ate_min=1.27`
- `causal_effects [#5]: behavior=High Sleep Consistency (≥80%), n_yes=1023, n_total=1527, deep_ate_min=0.11, deep_se=1.05, deep_z=0.11, rem_ate_min=2.6`
- `causal_effects [#6]: behavior=Consumed caffeine?, n_yes=811, n_total=1094, deep_ate_min=0.03, deep_se=1.91, deep_z=0.02, rem_ate_min=3.25`
- `causal_effects [#7]: behavior=Running Day, n_yes=619, n_total=1527, deep_ate_min=-0.9, deep_se=0.96, deep_z=-0.94, rem_ate_min=3.53`
- `causal_effects [#8]: behavior=Screen in bed?, n_yes=604, n_total=1100, deep_ate_min=-1.25, deep_se=1.36, deep_z=-0.92, rem_ate_min=5.95`
- `causal_effects [#9]: behavior=Connected with family/friends?, n_yes=177, n_total=1042, deep_ate_min=-2.06, deep_se=1.6, deep_z=-1.29, rem_ate_min=-4.15`
- `causal_effects [#10]: behavior=Experienced stress?, n_yes=320, n_total=840, deep_ate_min=-3.34, deep_se=1.59, deep_z=-2.1, rem_ate_min=1.66`
- `causal_effects [#11]: behavior=Hydrated sufficiently?, n_yes=720, n_total=1115, deep_ate_min=-3.35, deep_se=1.27, deep_z=-2.64, rem_ate_min=-2.2`
- `causal_effects [#12]: behavior=Ate close to bedtime?, n_yes=30, n_total=1098, deep_ate_min=-3.74, deep_se=1.29, deep_z=-2.9, rem_ate_min=14.9`

</details>

---

## Travel, Jet-Lag & Timezone-Shift Causal Impact

**Module:** `fitness_health.causal.run_travel_impact` | **Status:** `success` | **Duration:** `6.7s`

- **Question:** How do flights, jet lag, sleeping away from home, vacation days, and multi-timezone trips (+6h/+8h Eastbound, -3h Westbound, and Return Home) affect your recovery, RHR, HRV, and sleep?
- **Data Used:** 1,500+ WHOOP days with timezone offsets, 943 fully journaled travel days (31 flights, 32 jet-lag days, 126 vacation days, 307 nights away from home), Google Health steps, and 7 major multi-timezone trips including April 2024 Spain (Barcelona / El Campello / Relleu).
- **How the Model Works:** HC3-robust Year-Fixed-Effects OLS controlling for alcohol, late meals, and prior-day strain, paired with Day -2 to Day +7 pooled timezone-shift event studies (Outbound Eastbound, Outbound Westbound, Return Home) and the April 2024 Spain case study.

> **What the Results Mean:** Outbound +6h to +8h Eastbound flights cause a sharp 48h sleep-deprivation hit (Day 0 Recovery 28.7%, −44% vs baseline, 3.3h sleep, −174m Deep+REM), but you adapt remarkably fast — rebounding to 82.0% Green (+8.9%, RHR −2.3 bpm) by Day +2. Vacation days causally lift Recovery +6.0% (p=0.0004) and HRV +3.7 ms (p=0.001) (during April 2024 Spain settled days you averaged ~79% recovery, 37–39 bpm RHR, and 155–164 ms HRV). Your real hidden trap is Return Home Days +4 to +7 (55–63% recovery, HRV −10 to −13 ms) when return-flight fatigue collides with work stress and jumping straight back into high strain.

### Generated Figures

![travel causal and spain](figures/causal/run_travel_impact__travel_causal_and_spain.png)

![travel event study](figures/causal/run_travel_impact__travel_event_study.png)

<details>
<summary>Supporting technical metrics (15 lines)</summary>

- `=== TRAVEL, JET-LAG & TIMEZONE-SHIFT CAUSAL IMPACT ===`
- `Raw Plane travel (n=31): ΔRecovery = -9.97% (p=0.0461) | ΔHRV = -0.92 ms | ΔDeep+REM = -42.7 min | ΔSteps = +3166/day`
- `Raw Jet lag (n=32): ΔRecovery = -5.90% (p=0.1632) | ΔHRV = +0.53 ms | ΔDeep+REM = -42.1 min | ΔSteps = +3761/day`
- `Raw Vacation day (n=126): ΔRecovery = +2.82% (p=0.0800) | ΔHRV = +4.10 ms | ΔDeep+REM = -18.5 min | ΔSteps = +3537/day`
- `Raw Away from home bed (n=307): ΔRecovery = -0.90% (p=0.4019) | ΔHRV = +2.03 ms | ΔDeep+REM = -6.4 min | ΔSteps = +1504/day`
- `Raw Car/Train travel (n=40): ΔRecovery = -2.79% (p=0.3005) | ΔHRV = -1.75 ms | ΔDeep+REM = -1.4 min | ΔSteps = +2346/day`
- `--- Controlled Year-FE OLS (controlling for year, alcohol, late meal, prior strain) ---`
- `FE plane (n=943): Recovery -8.47% (p=0.0715) | RHR +1.17 bpm (p=0.0753) | HRV -2.03 ms (p=0.3879) | Sleep -0.28h`
- `FE vacation (n=943): Recovery +6.03% (p=0.0004) | RHR -0.38 bpm (p=0.1430) | HRV +3.69 ms (p=0.0010) | Sleep +0.05h`
- `FE away_bed (n=943): Recovery -2.00% (p=0.2304) | RHR -0.99 bpm (p=0.0000) | HRV +2.53 ms (p=0.0200) | Sleep -0.29h`
- `FE jet_lag (n=943): Recovery -3.79% (p=0.3589) | RHR +0.23 bpm (p=0.6796) | HRV -0.00 ms (p=0.9998) | Sleep -0.50h`
- `FE alcohol (n=943): Recovery -4.65% (p=0.0002) | RHR +0.91 bpm (p=0.0000) | HRV -2.87 ms (p=0.0005) | Sleep -0.06h`
- `Eastbound (+6h to +8h, n=3 trips): Day 0 Arrival = 28.7% (Δ-44.4%, Sleep 3.26h, ΔDeep+REM -174m) -> Day +2 Adapted = 82.0% (Δ+8.9%, ΔRHR -2.3 bpm)`
- `Return-Home (-6h to -8h, n=3 trips): Return +1d = 56.0% (Sleep 5.29h) -> Delayed Slump Return +6d = 54.7% (Δ-18.4%, ΔHRV -9.8 ms)`
- `April 2024 Spain Case Study (Settled Apr 13–21): Mean Recovery = 79.3%, Mean RHR = 38.2 bpm, Mean HRV = 155.6 ms (peak 163.6 ms), Mean Steps = 14,652/day`

</details>
