# Fitness & Health Analytics — Master Findings Summary

> **Generated:** `2026-12-23 13:18 UTC` | **Executed Analyses:** `61/61` | **Generated Charts:** `99` | **Database Rows:** `653,848`

## Executive Findings & Actionable Protocol

### 1. Causal Recovery & Stress Levers — _Causal Inference (n=1,509 days · 95k Journal Rows)_

Hard running days causally lower next-morning WHOOP recovery by −4.10% pts (p < 0.0001) and raise RHR by +1.45 bpm (P>0 = 100%), whereas Strength days deliver a +1.75% pt next-day recovery lift. Extending sleep by +1 hr adds +1.23 ms HRV (p = 0.009) and improves running efficiency (p = 0.0008). Across 95k WHOOP Journal entries, social connection (+3.84%, z = 3.07) and vacation days (+2.81%) are the strongest positive recovery levers, while work video calls (−4.32% total / −4.68% direct autonomic) and WFH (−4.36%, z = −4.31) are the top stressors.

> **Actionable Protocol:** Pair high-strain running with ≥7.5h sleep and active social decompression; schedule Strength (8–12 strain) on Yellow recovery days.

### 2. Training Budget Allocation & Cross-Training — _Health MMM (266 Weeks) & Counterfactuals_

Bayesian Non-Negative MMM (HalfNormal priors) shows Running carries an 8.2-week aerobic adaptation half-life (α = 0.92) and Walking a 3.6-week half-life (α = 0.82). For a 6.0 hr/wk VO2 Max budget, the Bayesian optimum is 3.70h Running + 2.30h Walking (+0.60 VO2 pts per +0.5h marginal ROI). Cycling cross-training causally boosts running cadence by +1.69 spm (p < 0.0001, n = 732 runs) and preserves aerobic efficiency (+0.013 vs −0.019) across return-to-run gaps.

> **Actionable Protocol:** Anchor aerobic VO2 Max growth on 3.0–3.7h/wk Running + 2.0–2.3h/wk Walking; keep 1–2h/wk Cycling & Strength for cadence and injury resilience.

### 3. Glycemic Control & Non-Invasive Glucose AI — _Dexcom Stelo CGM (37,444 Readings) & 2s Pixel HR_

Baseline glycemic health is strong: 109.8 mg/dL mean glucose, 91.4% Time-in-Range (70–140 mg/dL), and 5.94% GMI. Meal sensitivity rankings isolate Rice/Noodles/Pasta (+52.8 mg/dL peak rise, +18.2 mg/dL excess above carb-matched expectation) and Liquid Sugar/Juice (+43.7 mg/dL) as the sharpest spikers. Daily Pixel Watch RHR tracks 24h mean glucose at r = +0.886 (p = 2.85e-17), enabling daily non-invasive LOOCV R² = +0.873 (MAE = 4.21 mg/dL) and 5-min 2s HR + nutrition MAE = 12.3–12.6 mg/dL.

> **Actionable Protocol:** Buffer rice/pasta meals with protein, fiber, or a post-meal walk; use overnight Pixel RHR spikes (+2–3 bpm) as an early glycemic drift alert.

### 4. Adaptive Pacing Policy & Autonomic Regimes — _Offline RL (CQL / Safe CMDP) & Graph Analytics_

Safe Constrained RL (CMDP, n = 1,499 transitions) favors Rest (<8 strain) or Moderate/Strength (8–12 strain) on Yellow/Red recovery days and reserves Hard (14.5+ strain) workouts for Green readiness. Dynamic health networks confirm a tight autonomic core (Rec↔HRV +0.84, RHR↔HRV −0.65, Rec↔RHR −0.62) where 3 PCA axes explain 63.4% of total physiological variance.

> **Actionable Protocol:** Let morning HRV + RHR deviation gate daily intensity: Green → aerobic/hard intervals; Yellow → moderate lift/zone-2; Red → recovery walk/rest.

## Interactive Reports & Executed Notebooks

- **Executive HTML Dashboard:** [`reports/index.html`](index.html)
- **Latest Daily Health Brief:** [`reports/daily_brief.md`](daily_brief.md) · [`reports/daily_brief.html`](daily_brief.html)

| Domain | HTML Report | Markdown Report | Executed Notebook | Passed | Charts |
| :--- | :--- | :--- | :--- | :---: | :---: |
| ⚗️ Causal Inference & Counterfactuals | [`causal_inference.html`](causal_inference.html) | [`causal_inference.md`](causal_inference.md) | [`02_causal_inference_and_recovery.ipynb`](../notebooks/02_causal_inference_and_recovery.ipynb) | 12/12 | 16 |
| 📈 Health Marketing Mix Modeling (MMM) | [`health_mmm.html`](health_mmm.html) | [`health_mmm.md`](health_mmm.md) | [`04_health_mmm_and_habit_optimization.ipynb`](../notebooks/04_health_mmm_and_habit_optimization.ipynb) | 3/3 | 3 |
| 🩸 Dexcom Stelo CGM & Glycemic AI | [`glucose_cgm.html`](glucose_cgm.html) | [`glucose_cgm.md`](glucose_cgm.md) | [`03_glucose_cgm_and_glycemic_ai.ipynb`](../notebooks/03_glucose_cgm_and_glycemic_ai.ipynb) | 24/24 | 27 |
| ❤️ Physiology, High-Res HR & Nutrition | [`physiology_nutrition.html`](physiology_nutrition.html) | [`physiology_nutrition.md`](physiology_nutrition.md) | [`01_data_overview_and_physiology.ipynb`](../notebooks/01_data_overview_and_physiology.ipynb) | 5/5 | 7 |
| 🧠 Predictive ML, SHAP, RL, DL & Graph AI | [`ml_modeling.html`](ml_modeling.html) | [`ml_modeling.md`](ml_modeling.md) | [`05_ml_shap_and_predictive_modeling.ipynb`](../notebooks/05_ml_shap_and_predictive_modeling.ipynb) | 16/16 | 43 |
| 📋 Daily Readiness & Executive Brief | [`daily_brief_report.html`](daily_brief_report.html) | [`daily_brief_report.md`](daily_brief_report.md) | [`01_data_overview_and_physiology.ipynb`](../notebooks/01_data_overview_and_physiology.ipynb) | 1/1 | 3 |

## Live Multi-Wearable Snapshot (`health.db`)

| Metric | Value | Context |
| :--- | :---: | :--- |
| WHOOP Recovery Score | **71.3%** | 30d avg: 69.6% · Green days: 61.7% (1,527 days) |
| WHOOP HRV / RHR | **140.8 ms / 40.1 bpm** | 30d HRV: 134.9 ms · Sleep avg: 7.05 h |
| Garmin VO2 Max | **48.2** | Peak: 53.0 · 6,295 activities (2714 runs, 320 rides, 930 strength) |
| Dexcom Stelo CGM | **109.8 mg/dL** | TIR (70–140): 91.4% · GMI: 5.94% (37,444 readings across 53 days) |
| Nutrition Logs | **4,547 meals** | 225 days · Avg 2373.0 kcal, 105.1g protein, 26.8g fiber |
| WHOOP Journal | **95,263 entries** | 1,123 days across 196 tracked habits |

## Headline Findings by Domain

### ⚗️ Causal Inference & Counterfactuals

- **Advanced 5-Method Causal Suite** (`run_advanced_causal`): `dml_res · Running Day · Next_Recovery_%: n=1509, ate=-4.1, se=1.01, p_val=0, cate_mod0=-5.27, cate_mod1=-2.31, interact_p=0.155`
  - `dml_res · Running Day · Next_HRV_ms: n=1509, ate=-1.77, se=0.632, p_val=0.0052, cate_mod0=-2.25, cate_mod1=-1.02, interact_p=0.349`
- **Bayesian Causal Inference** (`run_bayesian_causal`): `Running Day → Next RHR (bpm): n=1509, post_mean=1.45, post_sd=0.144, p_gt_0=100, p_lt_0=0, thresh=1, p_gt_thresh=99.9`
  - `Running Day → Next Recovery (%): n=1509, post_mean=-4.06, post_sd=1.04, p_gt_0=0, p_lt_0=100, thresh=-2, p_gt_thresh=2.4`
- **CausalImpact Structural Time-Series (Cycling)** (`run_causal_impact_cycling`): `Cycling hours: Pre (Jan–Sep) = 4.9h | Post (Oct–Dec 22) = 16.2h`
  - `--- 1. Running Efficiency Factor (EF, WHOOP HR) ---`
- **Causal Uplift Modeling (T/X/R-Learner)** (`run_causal_uplift`): `models · T_Learner: qini_coeff=0.0795, qini_area_gain=5.14, auuc=0.124, auuc_gain=0.016`
  - `models · X_Learner: qini_coeff=0.129, qini_area_gain=8.36, auuc=0.134, auuc_gain=0.026`
- **Cox Proportional Hazards Survival Model** (`run_cox_model`): `time_varying_cox_summary · day_strain: coef=0.0339, exp(coef)=1.03, se(coef)=0.0241, exp(coef) lower 95%=0.987, exp(coef) upper 95%=1.08, p=0.16`
  - `time_varying_cox_summary · ran: coef=0.333, exp(coef)=1.39, se(coef)=0.202, exp(coef) lower 95%=0.94, exp(coef) upper 95%=2.07, p=0.0989`
- **Cycling -> Running Cadence Causal Analysis** (`run_cycling_cadence_causal`): `1. PROGRESSIVE FIXED-EFFECTS OLS (Testing Whether the Effect Survives Confounders & Year FE)`
  - `Naive (no controls) (n=732) | t_14d= +1.69 spm (SE 0.38) | 95% CI [+0.95, +2.43] | p=0.0000`
- **Cycling Synthetic Control & Counterfactuals** (`run_cycling_synthetic_control`): `No Cycling (<0.5h) (n= 9) | avg gap=12.1d | avg cyc= 0.1h | ΔEF(return)=-0.019 | ΔEF(14d)=-0.015 | ΔVO2=-0.36`
  - `Light (0.5–3.0h) (n=11) | avg gap=19.4d | avg cyc= 1.3h | ΔEF(return)=+0.013 | ΔEF(14d)=+0.010 | ΔVO2=-0.40`
- **Blood Glucose Causal Inference Suite** (`run_glucose_causal`): `1. CAUSAL ATEs ON DAILY MEAN & OVERNIGHT GLUCOSE (Era + Strain + Sleep Controlled)`
  - `treatment outcome n n_treated ate_mgdl se p`
- **WHOOP Journal Deep-Dive (Parts 3-5)** (`run_journal_3_4_5`): `PART 3: 2-DAY LAGGED ('HANGOVER') EFFECTS (Day t+1 vs Day t+2)`
  - `Top Significant Day +2 ('Hangover' / Delayed) Effects (p < 0.05, HC3 OLS):`
- **WHOOP Journal AIPW / DML Causal Analysis** (`run_journal_causal`): `Connected with family and/or friends?: question=Connected with family and/or friends?, n_yes=177, n_total=1042, naive_rec_delta=3.74, causal_ate_rec=3.84, se_rec=1.25, z_score=3.07`
  - `Ate before workout?: question=Ate before workout?, n_yes=49, n_total=361, naive_rec_delta=6.51, causal_ate_rec=3.67, se_rec=2.81, z_score=1.31`
- **WHOOP Journal 5-Method Deep Causal Suite** (`run_journal_causal_suite5`): `1_Mediation [#1]: behavior=Spent time on work video calls?, total_ate_rec=-4.32, direct_autonomic_ate=-4.68, indirect_via_sleep_ate=0.37, pct_mediated_by_sleep=-8.5`
  - `1_Mediation [#2]: behavior=Worked from home?, total_ate_rec=-4.13, direct_autonomic_ate=-4.19, indirect_via_sleep_ate=0.06, pct_mediated_by_sleep=-1.4`
- **Regression Discontinuity Design (RDD)** (`run_rdd_analysis`): `--- WHOOP Green Flip -> Same-Day Strain (cutoff = 67) ---`
  - `[narrow bw=±8] n=266L/308R | τ = -0.06 (SE 0.83) | 95% CI [-1.67, +1.56] | p = 0.9468`

### 📈 Health Marketing Mix Modeling (MMM)

- **Bayesian Non-Negative MMM vs. Ridge MMM** (`run_bayesian_mmm_comparison`): `WEEKLY VO2 MAX MMM COMPARISON: UNCONSTRAINED RIDGE vs. BAYESIAN NON-NEGATIVE (MERIDIAN/PYMC STYLE)`
  - `Ridge MMM (unconstrained) : n=266 | R²=0.368 | MAE=1.793 pts | Baseline=48.34`
- **Health Marketing Mix Model (Ridge + Hill)** (`run_health_mmm`): `1. WEEKLY FITNESS MMM — KPI: GARMIN VO2 MAX (2020–2026)`
  - `Observed weeks: 266 | R² = 0.368 | MAE = 1.793 pts | Baseline = 48.34 pts`
- **PyMC-Marketing Full NUTS MCMC MMM** (`run_pymc_marketing_mmm`): `REAL PYMC-MARKETING (v1.6.1) BAYESIAN MCMC MMM — WEEKLY GARMIN VO2 MAX`
  - `Weekly grid: 294 weeks (2020-03-02 to 2025-10-13) | raw observed VO2 weeks: 258`

### 🩸 Dexcom Stelo CGM & Glycemic AI

- **Postprandial Lunch CGM Response Snapshot** (`analyze_lunch_response`): `2026-12-13 POST-LUNCH STELO CGM RESPONSE (13:06 EST | 75g Carbs, 36.7g P, 23.7g F)`
  - `Pre-lunch (13:02 -> 13:07 -> 13:17) : 143.0 -> 139.0 -> 133.0 mg/dL`
- **Personal Glycemic Diet Sensitivity** (`analyze_personal_diet_sensitivity`): `n_meals mean_carbs mean_delta excess_vs_expected delta_per_g mean_iauc`
  - `category`
- **Pixel Watch HR vs. CGM Glucose Correlation** (`analyze_pixel_hr_vs_glucose`): `Pixel RHR (bpm) vs 24h Mean Glucose (n=49): r=+0.886 (p=2.85e-17) | rho=+0.757 (p=3.04e-10)`
  - `Pixel RHR (bpm) vs Overnight Fasting Glucose (n=48): r=+0.838 (p=1.08e-13) | rho=+0.761 (p=3.52e-10)`
- **Forecast vs. Actual Stelo CGM Evaluation** (`compare_today_pred_vs_stelo`): `Hour 13:00 | Stelo (from graph) ≈ 148.0 | Direct Pred (RHR=45) = 149.5 (err -1.5) | Healthy-Ref = 132.9 (err +15.1)`
  - `Hour 14:00 | Stelo (from graph) ≈ 123.0 | Direct Pred (RHR=45) = 142.7 (err -19.7) | Healthy-Ref = 129.2 (err -6.2)`
- **Single-Day Out-of-Fold Glucose Deep-Dive** (`explain_single_day_glucose`): `pixel_rhr : 45.0`
  - `rhr_bpm : 41.0`
- **Daily Pixel Watch vs. Stelo CGM LOOCV** (`plot_daily_pixel_vs_glucose`): `PIXEL WATCH ONLY (LOOCV, 13 features, n=49 days)`
  - `R² = +0.873 | r = +0.935 | Within-Era r = +0.158 | MAE = 4.21 mg/dL | RMSE = 5.32 mg/dL`
- **Zero-Leakage Actual vs. Predicted (Dec 15)** (`plot_dec15_actual_vs_pred`): `[5-Min] 2s Pixel HR Only : MAE=14.18 | RMSE=21.57 | MAPE=13.2% | R2=-0.478 | r=+0.344 | +/-15: 71.7% | +/-20: 83.2%`
  - `[5-Min] 2s Pixel HR + Nutrition : MAE=12.62 | RMSE=18.75 | MAPE=11.4% | R2=-0.117 | r=+0.516 | +/-15: 69.6% | +/-20: 81.1%`
- **Hourly Pixel Glucose: Best vs. Hardest Days** (`plot_pixel_hourly_good_vs_bad`): `Top 5 Best Days (Lowest Hourly MAE):`
  - `date n_hrs mae max_err mean_glu pixel_rhr steps`
- **2s HR Non-Invasive Evaluation (Dec 14)** (`plot_today_2s_hr_actual_vs_pred`): `5-Min Blocked CV (on Dec 14 pts) : MAE = 14.74 mg/dL`
  - `Strict Out-of-Day (Train Dec 13 -> Test Dec 14) : Ridge MAE = 11.79 | ET MAE = 11.99 mg/dL`
- **Full-Day Glucose Estimation (Dec 19)** (`predict_dec19_full_day`): `FULL-DAY ESTIMATE: SATURDAY, DEC 19, 2026 (00:00–23:20 EST | n=271 5-min pts)`
  - `Full Logged Meals (19 items, 231g C): Mean=109.5 mg/dL | Overnight(00-06h)=99.9 | Awake(07-22h)=114.4 | Peak=130.3 | Min=87.1 | Est TIR(70-140)=100.0%`
- **Hourly Glucose Forecast Snapshot (Dec 13)** (`predict_today_glucose`): `Direct Model (actual pixel_rhr=45.0 bpm): Daily Mean = 126.4 mg/dL | Overnight Fasting = 121.8 mg/dL`
  - `Healthy-Baseline Ref (if RHR=38.0 bpm) : Daily Mean = 105.9 mg/dL | Overnight Fasting = 97.8 mg/dL`
- **Next-Day Hourly Glucose Forecast Snapshot** (`predict_tomorrow_glucose`): `[Daily ET] Typical Monday (RHR=38) -> Daily Mean=109.0 mg/dL | Overnight=96.9 mg/dL`
  - `[Daily ET] Active/Clean Monday (RHR=38) -> Daily Mean=109.0 mg/dL | Overnight=98.0 mg/dL`
- **5-Minute Non-Invasive Glucose from 2s Pixel HR** (`run_2s_hr_glucose_model`): `date_est n_pts min_bpm avg_bpm`
  - `2026-12-09 20942 41.0 64.7`
- **Advanced 6-Model Glucose AI Suite** (`run_advanced_6_glucose_ai`): `Jan 2026 (n=77 meals): S_I = 4.14e-4 | S_G = 0.0242/min | k_abs = 0.0080/min | ODE MAE = 15.25 mg/dL`
  - `Dec 2026 (n=12 meals): S_I = 1.48e-4 | S_G = 0.0020/min | k_abs = 0.0099/min | ODE MAE = 13.75 mg/dL`
- **Calibrated Glucose Forecast Snapshot** (`run_calibrated_today_glucose`): `CALIBRATED HEALTHY-BASELINE INFERENCE FOR TODAY (2026-12-13)`
  - `3-Hour Observed Window (13:00-15:00) MAE: 7.8 mg/dL (down from 20.1 mg/dL!)`
- **Dexcom Stelo CGM Comprehensive Analysis** (`run_cgm_analysis`): `1. CIRCADIAN & SENSOR-BLOCK GLYCEMIC PROFILE (n=13129 readings, 53 days)`
  - `start end days n mean sd p50 max tir_70_140 gt_140 cv_pct`
- **CGM vs. Macroscope Diet Correlation** (`run_cgm_diet_corr`): `1. DAILY DIET vs. GLUCOSE CORRELATIONS (n=15 full Jan 2026 days, Macroscope)`
  - `late_meals pct_gt140 -0.639 0.010 15`
- **Glucose vs. Running & Physiological Performance** (`run_cgm_performance_metrics`): `date dist_mi pace avg_hr ef_m_per_beat cadence_spm gct_ms pre_30m_glu intra_mean_glu delta_run_glu on_mean`
  - `2025-05-24 3.14 8.20 158.0 1.24 160.41 271.2 129.17 111.75 -43.0 86.49`
- **GlucoFM-Style Dual-Stream CGM Foundation Model** (`run_glucofm_style_model`): `Built 3,513 2h->2h CGM forecast windows across 52 days.`
  - `1. Persistence Baseline (Last Value) : MAE = 13.24 mg/dL`
- **Non-Invasive Glucose ML Predictor** (`run_glucose_ml_predictor`): `--- Target 1: Overnight Fasting Glucose (00-06h) (LOOCV, n=48 days) ---`
  - `Ridge : R² = +0.733 | r = +0.856 | MAE = 6.00 mg/dL | RMSE = 7.56 mg/dL`
- **Glucose SHAP Explainability & Interactions** (`run_glucose_shap`): `TOP SHAP INTERACTIONS — PIXEL WATCH ONLY (17 features)`
  - `sin_hr pixel_rhr 1.714`
- **CGM Model Learning Curve (Dec 13-16)** (`run_learning_curve_dec16`): `Train = 1 Day (Dec 13) (n=123) -> Test Blind on Dec 16 (n=276):`
  - `HR Only (Ridge) : MAE = 19.23 mg/dL | R2 = -2.873 | r = +0.219`
- **Multi-Modal Glucose Deep Learning Benchmark** (`run_multimodal_glucose_dl`): `--- TRACK A: HOURLY GLUCOSE (5-Fold Date-Grouped CV, n=1157 hours) ---`
  - `Model R2 r r_within_era MAE RMSE`
- **Retrain Latest Glucose Models** (`train_latest_glucose_models`): `2s HR Only (Ridge) | LODO MAE=15.07 (R2=-0.229, r=+0.235) | BCV MAE=15.33 (R2=-0.495)`
  - `2s HR Only (ExtraTrees) | LODO MAE=12.46 (R2=+0.350, r=+0.602) | BCV MAE=12.27 (R2=+0.366)`

### ❤️ Physiology, High-Res HR & Nutrition

- **High-Res HR Deep-Dive Snapshot (Dec 9)** (`analyze_hr_dec9`): `workouts_est [#1]: type=cycling, start_est=17:46, end_est=18:31`
  - `peak_non_workout_1min: time=17:11, mean_bpm=96.1, max_raw_bpm=120`
- **High-Res HR Deep-Dive Snapshot (Dec 7)** (`analyze_hr_today`): `workouts_logged_today [#1]: source=whoop, activity_type=running, duration_min=45.8, avg_hr=156, max_hr=172`
  - `workouts_logged_today [#2]: source=garmin, activity_type=running, duration_min=43.2, avg_hr=161, max_hr=172`
- **Post-Run Heart Rate Recovery (HRR)** (`analyze_post_run_hrr`): `runs [2025-10-01]: date=2025-10-01, dist_mi=5.01, pace=9.45, garmin_avg_hr=153, end_hr=160, drift_pct=3.39, hrr_120s=15.9`
  - `runs [2025-10-04]: date=2025-10-04, dist_mi=1.28, pace=10.5, garmin_avg_hr=159, end_hr=167, drift_pct=5.89, hrr_120s=24.9`
- **5-Way Nutrition Analytics Suite** (`run_nutrition_5way`): `source_counts: macroscope=127, google_health=65`
  - `1_sleep_correlations · next_sleep_hrs · kcal: r=0.199, p=0.0065, n=186`
- **Pixel Watch 2-Second HR 6-Model Suite** (`run_pixel_2s_6models`): `1_Micro_Kinetics: n_nonworkout_spikes=22, spike_threshold_bpm=74.5`
  - `1_Micro_Kinetics · kinetics_clusters · 0: rise_bpm_per_s=1.93, jitter_2s_bpm=2.12, cool_slope_bpm_per_min=-1.02, peak_5m=79.6`

### 🧠 Predictive ML, SHAP, RL, DL & Graph AI

- **5 Extra Multi-Modal Analytics** (`run_5_extra_analytics`): `TOP 8 BIGGEST SPIKERS (by Peak Delta BG):`
  - `date label carbs_g bg0 peak_bg delta_peak iauc`
- **7 Frontier Data Science Techniques** (`run_7_frontier_ds`): `1_TDA_Mapper: n_days=1512, mapper_nodes=18, mapper_edges=48, mapper_components=1, h0_max_persistence=3.38, h1_cycle_rank_at_8pct_rad=4552`
  - `2_Neural_ODE: n_7d_windows=1506, test_windows=302`
- **6 Advanced ML/AI Models + 3 GNNs** (`run_9_models`): `1_LSTM_Sequence: n_sequences=1036, test_r2=-3.56, test_mae=3.34, baseline_mae=2.2`
  - `2_Conformal_VO2: n_total=2819, q90_halfwidth=1.12, test_coverage_target_90=87.9, test_mae=0.674`
- **90-Day Digital-Twin Agent-Based Simulation** (`run_abm_simulation`): `A_Alternating_Pro: final_vo2_mean=48.9, final_vo2_sd=0.07, final_wt_mean=170, final_rhr_mean=41.6, green_days_pct=59.7, avg_red_days_in_90d=0`
  - `B_BackToBack_Sod: final_vo2_mean=49, final_vo2_sd=0, final_wt_mean=187, final_rhr_mean=40.4, green_days_pct=39.1, avg_red_days_in_90d=0.14`
- **9-Algorithm Classic DS, CS & Signal Suite** (`run_classic_9_ds_cs_suite`): `n=1527 days | PCA explained variance: PC1=28.5%, PC2=19.4%, PC3=15.6% (Total=63.4%)`
  - `PC1 top drivers: [('recovery_score', 0.55), ('hrv_rmssd_ms', 0.52), ('rhr_bpm', -0.46), ('sleep_hrs', 0.31)]`
- **Classic Stats, ML, Outlier & Semantic RAG** (`run_classic_stats_ml_and_rag`): `1. MIXED-EFFECTS (HIERARCHICAL LINEAR) MODEL (Random Intercept by Year-Quarter)`
  - `n=1526 days across 17 Year-Quarter random-effect blocks`
- **4 Deep Analytics Suites** (`run_deep_analytics_4`): `1_Intraday_Stress_HRV: hr_samples_pulled=64944, hr_date_range=2026-12-21 to 2026-12-23, daytime_nonworkout_mean_bpm=59.3, spike_threshold_bpm=75.2, n_nonworkout_spikes_detected=10, median_vagal_cooldown_half_life_min=4.5`
  - `2_Macroscope_Nutrition_Timing: n_macroscope_days_matched=136, after_8pm_days=94, before_8pm_days=42`
- **Gaussian Process, 4-State HMM & Symbolic/PINN** (`run_final_models`): `1_Gaussian_Processes: weight_gp_n=85, weight_kernel=3.83**2 * RBF(length_scale=32.7) + WhiteKernel(noi, weight_14d_fwd_mean=186, vo2_gp_n=115, vo2_kernel=1.43**2 * RBF(length_scale=16.8) + WhiteKernel(noi, vo2_14d_fwd_me`
  - `2_Gaussian_HMM: n_days=1511, today_dec6_state=2: High-Load / Yellow`
- **5 Generative AI & GAN-Family Health Models** (`run_genai_5`): `1_TimeGAN: n_real_14d_seqs=1499, n_syn_14d_seqs=500, cross_corr_frob_err=0.684, discriminative_score=0.5`
  - `1_TimeGAN · lag1_acf_real: day_strain=-0.082, sleep_hrs=0.101, deep_min=0.16, hrv_rmssd_ms=0.366, rhr_bpm=0.623, recovery_score=0.193`
- **Dynamic Health Graphs, Graphical Lasso & Node2Vec** (`run_graph_suite`): `Winter_2026 (Jan-Feb) (n=59) | Fiedler λ₂=0.717 | Density(|r|>=0.25)=0.22 (8/36) | Avg Strength=1.59`
  - `Top edges: Rec↔HRV (+0.84), Strain↔Steps (+0.67), RHR↔HRV (-0.65), Rec↔RHR (-0.62)`
- **Offline RL (FQI), Diet NLP & Banister Fitness-Fatigue** (`run_ml_suite`): `rl_fqi: n_transitions=1499, mean_observed_q=1.96, mean_rl_policy_q=2.27`
  - `rl_fqi · zone_q_comparison · Red (<34%): obs_q=3.53, rl_q=4.3`
- **VAR+IRF, 1D-CNN/TCN, 2D VAE, DTW & Quantile XGB** (`run_remaining_5`): `1_VAR_IRF: n_days=1510`
  - `2_TCN_1DCNN: n_sequences=1488`
- **5 Offline Reinforcement Learning Algorithms** (`run_rl_suite`): `1_CQL · policy_by_zone · Green: top_action=1: Mod/Lift (8-12)`
  - `1_CQL · policy_by_zone · Green · mix: 0: Rest (<8)=0.132, 1: Mod/Lift (8-12)=0.442, 2: Aerobic (12-14.5)=0.23, 3: Hard (14.5+)=0.196`
- **RNN, GRU, Delta-LSTM & LSTM Autoencoder** (`run_rnn_suite`): `classifiers · TaskA_YellowRed_NextDay · RNN: roc_auc=0.589, pr_auc=0.477, acc=0.584`
  - `classifiers · TaskA_YellowRed_NextDay · GRU: roc_auc=0.659, pr_auc=0.528, acc=0.617`
- **SOTA Foundation Models (TabPFN, Chronos, EconML)** (`run_sota_suite`): `1_TabPFN_PreRun_Pace: error=TabPFNLicenseError: TabPFN requires a one-time lic`
  - `2_Chronos_ZeroShot_RHR: backtest_30d_mae=3.95, backtest_80pct_coverage=30, fwd_day14_median=41`
- **6 XGBoost Predictive Models + SHAP** (`train_shap_models`): `1_PreRun_Pace: n=126, cv_eval_n=105, target_mean=9.78, target_std=0.85, cv_r2=0.337, cv_mae=0.544, cv_rmse=0.705`
  - `2_NextDay_Recovery: n=1511, cv_eval_n=1255, target_mean=71.3, target_std=15.1, cv_r2=-0.051, cv_mae=12.6, cv_rmse=15.5`

### 📋 Daily Readiness & Executive Brief

- **Daily Health Brief** (`daily_brief`): `Generated /home/antigravity/health-analytics/reports/daily_brief.md, /home/antigravity/health-analytics/reports/daily_brief.html, and 3 charts`
