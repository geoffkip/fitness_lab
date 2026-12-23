# 🧠 Predictive ML, SHAP, RL, DL & Graph AI

> XGBoost + SHAP explainability, classic stats & RAG, signal processing, Offline RL, HMM/Gaussian Processes, 90-day ABM digital twins, GNNs, RNN/LSTM, and Generative AI.

- **Updated:** `2026-12-23 13:18 UTC`
- **Modules Succeeded:** `16/16`
- **Interactive HTML Version:** [`ml_modeling.html`](ml_modeling.html)
- **Companion Notebook:** [`05_ml_shap_and_predictive_modeling.ipynb`](../notebooks/05_ml_shap_and_predictive_modeling.ipynb)

## Module Execution Summary

| Module | Title | Status | Duration | Charts |
| :--- | :--- | :---: | :---: | :---: |
| `run_5_extra_analytics` | [5 Extra Multi-Modal Analytics](#run-5-extra-analytics) | `success` | 91.9s | 1 |
| `run_7_frontier_ds` | [7 Frontier Data Science Techniques](#run-7-frontier-ds) | `success` | 49.3s | 3 |
| `run_9_models` | [6 Advanced ML/AI Models + 3 GNNs](#run-9-models) | `success` | 16.4s | 3 |
| `run_abm_simulation` | [90-Day Digital-Twin Agent-Based Simulation](#run-abm-simulation) | `success` | 3.4s | 2 |
| `run_classic_9_ds_cs_suite` | [9-Algorithm Classic DS, CS & Signal Suite](#run-classic-9-ds-cs-suite) | `success` | 22.3s | 3 |
| `run_classic_stats_ml_and_rag` | [Classic Stats, ML, Outlier & Semantic RAG](#run-classic-stats-ml-and-rag) | `success` | 13.4s | 1 |
| `run_deep_analytics_4` | [4 Deep Analytics Suites](#run-deep-analytics-4) | `success` | 27.7s | 2 |
| `run_final_models` | [Gaussian Process, 4-State HMM & Symbolic/PINN](#run-final-models) | `success` | 18.9s | 2 |
| `run_genai_5` | [5 Generative AI & GAN-Family Health Models](#run-genai-5) | `success` | 90.2s | 2 |
| `run_graph_suite` | [Dynamic Health Graphs, Graphical Lasso & Node2Vec](#run-graph-suite) | `success` | 20.1s | 1 |
| `run_ml_suite` | [Offline RL (FQI), Diet NLP & Banister Fitness-Fatigue](#run-ml-suite) | `success` | 7.2s | 4 |
| `run_remaining_5` | [VAR+IRF, 1D-CNN/TCN, 2D VAE, DTW & Quantile XGB](#run-remaining-5) | `success` | 13.6s | 2 |
| `run_rl_suite` | [5 Offline Reinforcement Learning Algorithms](#run-rl-suite) | `success` | 8.7s | 2 |
| `run_rnn_suite` | [RNN, GRU, Delta-LSTM & LSTM Autoencoder](#run-rnn-suite) | `success` | 15.8s | 1 |
| `run_sota_suite` | [SOTA Foundation Models (TabPFN, Chronos, EconML)](#run-sota-suite) | `success` | 47.3s | 2 |
| `train_shap_models` | [6 XGBoost Predictive Models + SHAP](#train-shap-models) | `success` | 17.5s | 12 |

---

## 5 Extra Multi-Modal Analytics

**Module:** `fitness_health.modeling.run_5_extra_analytics` | **Status:** `success` | **Duration:** `91.9s`

Extended cross-domain glycemic, recovery, and training load analytics.

### Key Findings & Metrics

- `TOP 8 BIGGEST SPIKERS (by Peak Delta BG):`
- `date label carbs_g bg0 peak_bg delta_peak iauc`
- `2026-01-17 snack + snack (+2) 36.0 127.8 221.0 93.2 1516.6`
- `2026-01-21 lunch + lunch (+2) 320.0 131.2 215.0 83.8 2591.7`
- `2026-01-18 Analysis of a meal featuring a stuffed yello 276.0 113.0 195.0 82.0 4319.4`
- `2026-01-11 A portion of Chicken Pancit Bihon (Filipino 55.0 127.0 207.0 80.0 5292.5`
- `2026-01-16 breakfast + breakfast (+5) 488.0 118.5 194.0 75.5 4702.9`
- `2026-12-13 Mandarin + Orange Juice (+1) 102.0 105.5 178.0 72.5 3940.3`
- `2026-01-15 A balanced meal featuring cubed cod served o 357.6 124.5 196.0 71.5 3428.7`
- `2026-01-22 A healthy homemade meal consisting of a bowl 180.0 120.5 188.0 67.5 3535.3`
- `TOP 8 FLATTEST / BEST-TOLERATED MEALS (>=25g Carbs):`
- `2026-01-12 Analysis of two slices of Detroit-style squa 476.0 207.8 182.0 -25.8 0.0`
- `2026-01-24 A small serving of trail mix containing roas 56.0 179.8 159.0 -20.8 0.0`
- `2026-01-12 snack + snack (+4) 220.8 186.5 173.0 -13.5 0.0`
- `2026-01-22 lunch + lunch (+4) 92.1 153.2 147.0 -6.2 0.0`
- `2026-01-20 breakfast + breakfast (+1) 36.0 126.5 123.0 -3.5 0.0`
- `2026-01-24 snack + snack (+2) 52.8 151.0 150.0 -1.0 0.0`
- `2026-01-16 snack + snack (+19) 300.0 136.0 135.0 -1.0 0.0`

### Generated Figures

![extra 5 analytics](figures/modeling/run_5_extra_analytics__extra_5_analytics.png)

---

## 7 Frontier Data Science Techniques

**Module:** `fitness_health.modeling.run_7_frontier_ds` | **Status:** `success` | **Duration:** `49.3s`

Conformal prediction, optimal transport, topological/spectral, and causal discovery.

### Key Findings & Metrics

- `1_TDA_Mapper: n_days=1512, mapper_nodes=18, mapper_edges=48, mapper_components=1, h0_max_persistence=3.38, h1_cycle_rank_at_8pct_rad=4552`
- `2_Neural_ODE: n_7d_windows=1506, test_windows=302`
- `2_Neural_ODE · test_6d_continuous_mae: recovery_score=11.8, rhr_bpm=1.73, hrv_rmssd_ms=7.5`
- `3_Wavelet_Entropy_RQA: intraday_5min_points=779, dominant_wavelet_period_min=1.44e+03, ultradian_le_120m_power_pct=3.8, sample_entropy_rhr_60d=1.49, sample_entropy_rhr_365d=1.98, sample_entropy_hrv_60d=0, sample_entropy_`
- `4_NOTEARS_Causal_DAG: n_days=1512, n_discovered_edges=5`
- `4_NOTEARS_Causal_DAG · top_edges [#1]: from=hrv_rmssd_ms, to=recovery_score, weight=0.692`
- `4_NOTEARS_Causal_DAG · top_edges [#2]: from=hrv_rmssd_ms, to=rhr_bpm, weight=-0.466`
- `4_NOTEARS_Causal_DAG · top_edges [#3]: from=sleep_hrs, to=deep_min, weight=0.309`
- `4_NOTEARS_Causal_DAG · top_edges [#4]: from=recovery_score, to=sleep_hrs, weight=0.23`
- `4_NOTEARS_Causal_DAG · top_edges [#5]: from=recovery_score, to=respiratory_rate, weight=-0.17`
- `5_Inverse_RL: n_decision_days=1501, policy_accuracy_pct=41.4`
- `5_Inverse_RL · action_counts: Rest (<8)=487, Moderate (8-14)=606, Hard (>=14)=408`
- `5_Inverse_RL · implicit_reward_mod_vs_rest: recovery_score=-0.017, rhr_vs_med=-0.114, hrv_rmssd_ms=-0.153, sleep_hrs=0.067, prev_strain_3d=-0.169`
- `5_Inverse_RL · implicit_reward_hard_vs_rest: recovery_score=0.065, rhr_vs_med=-0.012, hrv_rmssd_ms=-0.141, sleep_hrs=0.206, prev_strain_3d=-0.256`
- `6_7_FPCA_and_CP_Tensor: fpca_n_days=3, tensor_rank2_var_explained_pct=-0.6`

### Generated Figures

![frontier fpca tensor](figures/modeling/run_7_frontier_ds__frontier_fpca_tensor.png)

![frontier notears irl](figures/modeling/run_7_frontier_ds__frontier_notears_irl.png)

![frontier tda node wavelet](figures/modeling/run_7_frontier_ds__frontier_tda_node_wavelet.png)

---

## 6 Advanced ML/AI Models + 3 GNNs

**Module:** `fitness_health.modeling.run_9_models` | **Status:** `success` | **Duration:** `16.4s`

End-to-end benchmark of deep tabular and Graph Neural Network architectures.

### Key Findings & Metrics

- `1_LSTM_Sequence: n_sequences=1036, test_r2=-3.56, test_mae=3.34, baseline_mae=2.2`
- `2_Conformal_VO2: n_total=2819, q90_halfwidth=1.12, test_coverage_target_90=87.9, test_mae=0.674`
- `3_Inverse_RL: n=1499, high_strain_rate=0.49`
- `3_Inverse_RL · inferred_policy_weights: recovery_score=-0.066, rhr_vs_med=-0.302, hrv_rmssd_ms=-0.005, sleep_hrs=0.136, strain_3d_sum=1.12, run_min_7d=0.132`
- `4_CausalImpact: intervention=2026-10-01 Indoor Cycling Pivot, post_days=30, actual_post_rhr_mean=39, counterfactual_rhr_mean=38.9, avg_causal_effect_bpm=0.14, ci_95_halfwidth=1.73, pre_std=1.82`
- `5_Mini_RAG · clean_protein_meal_matches [2026-09-04]: date=2026-09-04, pro=36.5, sod=805, sim=0.913, meal=[dinner] Balanced meal consisting of seasoned chic`
- `5_Mini_RAG · clean_protein_meal_matches [2026-03-17]: date=2026-03-17, pro=49, sod=800, sim=0.908, meal=[lunch] Homemade dinner consisting of a pasta dish`
- `5_Mini_RAG · clean_protein_meal_matches [2026-04-06]: date=2026-04-06, pro=41, sod=595, sim=0.895, meal=[dinner] A balanced meal consisting of a grilled c`
- `5_Mini_RAG · twin_runs_to_today [2026-10-25]: date=2026-10-25, mi=5, pace=9.08, avg_hr=162, avg_power_w=360, avg_cadence_spm=163, sim=0.983`
- `5_Mini_RAG · twin_runs_to_today [2026-11-28]: date=2026-11-28, mi=5.19, pace=8.86, avg_hr=164, avg_power_w=369, avg_cadence_spm=163, sim=0.949`
- `5_Mini_RAG · twin_runs_to_today [2023-07-08]: date=2023-07-08, mi=5, pace=9.29, avg_hr=157, avg_power_w=361, avg_cadence_spm=162, sim=0.928`
- `6_MultiTask_NN: n=1051`
- `6_MultiTask_NN · test_metrics · next_rhr: r2=0.348, mae=1.53`
- `6_MultiTask_NN · test_metrics · next_hrv: r2=0.025, mae=7.49`
- `6_MultiTask_NN · test_metrics · next_rec: r2=0.03, mae=11.9`
- `6_MultiTask_NN · test_metrics · next_rest_pct: r2=-0.116, mae=5.73`
- `7_GNN1_GAT_TwinDay: n_nodes=1509, n_edges=10532, test_r2=-9.74, test_mae=5.03, last_day=2026-12-05`
- `8_GNN2_Bipartite_Meal_GCN: n_meal_nodes=780, n_token_nodes=80, test_r2_sodium=0.538, test_mae_sodium_mg=247`

### Generated Figures

![adv9 causal impact](figures/modeling/run_9_models__adv9_causal_impact.png)

![adv9 lstm conformal](figures/modeling/run_9_models__adv9_lstm_conformal.png)

![adv9 subsystem graph](figures/modeling/run_9_models__adv9_subsystem_graph.png)

---

## 90-Day Digital-Twin Agent-Based Simulation

**Module:** `fitness_health.modeling.run_abm_simulation` | **Status:** `success` | **Duration:** `3.4s`

Simulates 200 digital-twin agents across 4 habit strategies calibrated to health.db.

### Key Findings & Metrics

- `A_Alternating_Pro: final_vo2_mean=48.9, final_vo2_sd=0.07, final_wt_mean=170, final_rhr_mean=41.6, green_days_pct=59.7, avg_red_days_in_90d=0`
- `B_BackToBack_Sod: final_vo2_mean=49, final_vo2_sd=0, final_wt_mean=187, final_rhr_mean=40.4, green_days_pct=39.1, avg_red_days_in_90d=0.14`
- `C_Bike_Strength: final_vo2_mean=48.3, final_vo2_sd=0, final_wt_mean=177, final_rhr_mean=40.8, green_days_pct=69.9, avg_red_days_in_90d=0.02`
- `D_Current_Baseline: final_vo2_mean=48.9, final_vo2_sd=0, final_wt_mean=184, final_rhr_mean=42.3, green_days_pct=52.1, avg_red_days_in_90d=0.04`

### Generated Figures

![abm 90d outcomes](figures/modeling/run_abm_simulation__abm_90d_outcomes.png)

![abm 90d trajectories](figures/modeling/run_abm_simulation__abm_90d_trajectories.png)

---

## 9-Algorithm Classic DS, CS & Signal Suite

**Module:** `fitness_health.modeling.run_classic_9_ds_cs_suite` | **Status:** `success` | **Duration:** `22.3s`

FFT spectral analysis, Kalman filter, changepoint detection, PCA/SVD, and graph algorithms.

### Key Findings & Metrics

- `n=1527 days | PCA explained variance: PC1=28.5%, PC2=19.4%, PC3=15.6% (Total=63.4%)`
- `PC1 top drivers: [('recovery_score', 0.55), ('hrv_rmssd_ms', 0.52), ('rhr_bpm', -0.46), ('sleep_hrs', 0.31)]`
- `PC2 top drivers: [('sleep_hrs', 0.54), ('rem_min', 0.5), ('deep_min', 0.46), ('hrv_rmssd_ms', -0.3)]`
- `Peak Sep-Oct 2026 (n=40): PC1=+0.80, PC2=-0.10 | Rec=72.5%, RHR=37.0, HRV=146.5`
- `Dec 2026 (n=22): PC1=-0.26, PC2=+0.89 | Rec=71.9%, RHR=40.8, HRV=135.2`
- `Stressed Jan-Feb 2026 (n=46): PC1=-0.20, PC2=+0.25 | Rec=68.8%, RHR=40.9, HRV=135.9`
- `DBSCAN (eps=1.8, min_samples=12): 1 dense core cluster(s), 197 outlier days (12.9%)`
- `2026-12-20: Rec=66% | RHR=41 | HRV=130.3 | Strain=5.1 | Sleep=5.5h`
- `2026-11-24: Rec=36% | RHR=47 | HRV=109.9 | Strain=4.5 | Sleep=6.8h`
- `2026-11-14: Rec=45% | RHR=46 | HRV=120.8 | Strain=8.2 | Sleep=7.9h`
- `2026-11-01: Rec=45% | RHR=47 | HRV=119.5 | Strain=12.3 | Sleep=9.2h`
- `2026-10-24: Rec=22% | RHR=40 | HRV=128.8 | Strain=13.6 | Sleep=2.9h`
- `Agglomerative (Ward) best k=3 (silhouette=0.113):`
- `Cluster 0 (n=828): Rec=63.9% | RHR=41.2 | HRV=135.7 | Strain=10.3 | Sleep=6.9h`
- `Cluster 1 (n=677): Rec=81.8% | RHR=38.6 | HRV=147.4 | Strain=11.2 | Sleep=7.3h`
- `Cluster 2 (n= 22): Rec=27.6% | RHR=43.1 | HRV=130.0 | Strain=9.5 | Sleep=3.7h`
- `3. ASSOCIATION RULE MINING (Apriori on 95,263 WHOOP Journal rows)`
- `Matched 1122 journal-days x 61 habits | Base Yellow/Red rate=36.5%, Green rate=63.5%`

### Generated Figures

![classic 1 manifold cluster graph](figures/modeling/run_classic_9_ds_cs_suite__classic_1_manifold_cluster_graph.png)

![classic 2 apriori knn stl fft](figures/modeling/run_classic_9_ds_cs_suite__classic_2_apriori_knn_stl_fft.png)

![classic 3 kalman and dsp](figures/modeling/run_classic_9_ds_cs_suite__classic_3_kalman_and_dsp.png)

---

## Classic Stats, ML, Outlier & Semantic RAG

**Module:** `fitness_health.modeling.run_classic_stats_ml_and_rag` | **Status:** `success` | **Duration:** `13.4s`

MixedLM, LassoCV, ElasticNetCV, LightGBM, permutation tests, IsoForest/LOF, and TF-IDF+LSA RAG.

### Key Findings & Metrics

- `1. MIXED-EFFECTS (HIERARCHICAL LINEAR) MODEL (Random Intercept by Year-Quarter)`
- `n=1526 days across 17 Year-Quarter random-effect blocks`
- `Fixed effect hrv_rmssd_ms_z : coef= +3.06 ms per +1 SD | p=6.03e-23`
- `Fixed effect rhr_bpm_z : coef= -0.48 ms per +1 SD | p=0.191`
- `Fixed effect sleep_hrs_z : coef= -0.04 ms per +1 SD | p=0.886`
- `Fixed effect day_strain_z : coef= -0.77 ms per +1 SD | p=0.0013`
- `Fixed effect deep_min_z : coef= -0.47 ms per +1 SD | p=0.0918`
- `Fixed effect rem_min_z : coef= +0.27 ms per +1 SD | p=0.358`
- `Random-Intercept Variance=2.51 | Residual Variance=84.97 | ICC=0.029 (2.9% variance between quarters)`
- `2. REGULARIZATION & BOOSTING (LassoCV, ElasticNetCV, LightGBM, HistGBT)`
- `LassoCV (L1) : 5-Fold Time-Series CV MAE=7.34 ms | R2=+0.136`
- `ElasticNetCV (L1+L2) : 5-Fold Time-Series CV MAE=7.35 ms | R2=+0.133`
- `LightGBM : 5-Fold Time-Series CV MAE=7.62 ms | R2=+0.077`
- `HistGradientBoosting : 5-Fold Time-Series CV MAE=7.60 ms | R2=+0.076`
- `LassoCV Selected (13/13, alpha=0.004): [('hrv_rmssd_ms', 4.92), ('recovery_score', -1.81), ('respiratory_rate', 1.66), ('rhr_bpm', -0.95), ('day_strain', -0.65), ('rem_min', 0.65), ('pixel_rhr', -0.56), ('deep_min', -0.4`
- `LassoCV Zeroed Out: []`
- `LightGBM Top 5 Features (split count): [('hrv_rmssd_ms', np.int32(223)), ('respiratory_rate', np.int32(184)), ('day_strain', np.int32(156)), ('steps', np.int32(141)), ('sleep_consistency_pct', np.int32(136))]`
- `Day-of-Week Recovery Score: ANOVA F=8.93 (p=1.35e-09) | Kruskal-Wallis H=51.81 (p=2.03e-09)`

### Generated Figures

![classic stats ml outliers](figures/modeling/run_classic_stats_ml_and_rag__classic_stats_ml_outliers.png)

---

## 4 Deep Analytics Suites

**Module:** `fitness_health.modeling.run_deep_analytics_4` | **Status:** `success` | **Duration:** `27.7s`

Cross-wearable deep physiological analytics across health.db and Google Health streams.

### Key Findings & Metrics

- `1_Intraday_Stress_HRV: hr_samples_pulled=64944, hr_date_range=2026-12-21 to 2026-12-23, daytime_nonworkout_mean_bpm=59.3, spike_threshold_bpm=75.2, n_nonworkout_spikes_detected=10, median_vagal_cooldown_half_life_min=4.5`
- `2_Macroscope_Nutrition_Timing: n_macroscope_days_matched=136, after_8pm_days=94, before_8pm_days=42`
- `2_Macroscope_Nutrition_Timing · controlled_1sd_effects · next_rhr_bpm: last_meal_hr=-0.186, dinner_sodium=0.406, dinner_protein=0.115, total_kcal=0.455`
- `2_Macroscope_Nutrition_Timing · controlled_1sd_effects · next_hrv_rmssd_ms: last_meal_hr=0.452, dinner_sodium=-1.41, dinner_protein=-0.222, total_kcal=-1.06`
- `2_Macroscope_Nutrition_Timing · controlled_1sd_effects · next_respiratory_rate: last_meal_hr=-0.13, dinner_sodium=-0.007, dinner_protein=0.004, total_kcal=0.056`
- `2_Macroscope_Nutrition_Timing · controlled_1sd_effects · next_recovery_score: last_meal_hr=1.64, dinner_sodium=-3.06, dinner_protein=1.21, total_kcal=-0.206`
- `3_Running_Economy_2019_2026: total_garmin_runs=753`
- `3_Running_Economy_2019_2026 · ef_by_year [#1]: year=2020, n_runs=131, mean_ef=1.13, pace_at_155bpm=9.27, mean_pace=9.52`
- `3_Running_Economy_2019_2026 · ef_by_year [#2]: year=2021, n_runs=147, mean_ef=1.1, pace_at_155bpm=9.43, mean_pace=9.43`
- `3_Running_Economy_2019_2026 · ef_by_year [#3]: year=2022, n_runs=175, mean_ef=1.11, pace_at_155bpm=9.35, mean_pace=9.6`
- `3_Running_Economy_2019_2026 · ef_by_year [#4]: year=2023, n_runs=109, mean_ef=1.1, pace_at_155bpm=9.45, mean_pace=9.59`
- `3_Running_Economy_2019_2026 · ef_by_year [#5]: year=2024, n_runs=65, mean_ef=1.03, pace_at_155bpm=10.1, mean_pace=10.1`
- `3_Running_Economy_2019_2026 · ef_by_year [#6]: year=2025, n_runs=111, mean_ef=1.06, pace_at_155bpm=9.83, mean_pace=9.88`
- `3_Running_Economy_2019_2026 · ef_by_year [#7]: year=2026, n_runs=15, mean_ef=1.11, pace_at_155bpm=9.32, mean_pace=9.03`
- `3_Running_Economy_2019_2026 · recent_seasonal_ef [#1]: season=Fall, n=50, mean_ef=1.07, pace_at_155bpm=9.72`
- `3_Running_Economy_2019_2026 · recent_seasonal_ef [#2]: season=Spring, n=48, mean_ef=1.05, pace_at_155bpm=9.88`
- `3_Running_Economy_2019_2026 · recent_seasonal_ef [#3]: season=Summer, n=56, mean_ef=1.03, pace_at_155bpm=10.1`
- `3_Running_Economy_2019_2026 · recent_seasonal_ef [#4]: season=Winter, n=37, mean_ef=1.06, pace_at_155bpm=9.84`

### Generated Figures

![deep4 running fusion spo2](figures/modeling/run_deep_analytics_4__deep4_running_fusion_spo2.png)

![deep4 stress nutrition](figures/modeling/run_deep_analytics_4__deep4_stress_nutrition.png)

---

## Gaussian Process, 4-State HMM & Symbolic/PINN

**Module:** `fitness_health.modeling.run_final_models` | **Status:** `success` | **Duration:** `18.9s`

GP regression for Weight & VO2 Max, Gaussian HMM latent health states, and physics-informed models.

### Key Findings & Metrics

- `1_Gaussian_Processes: weight_gp_n=85, weight_kernel=3.83**2 * RBF(length_scale=32.7) + WhiteKernel(noi, weight_14d_fwd_mean=186, vo2_gp_n=115, vo2_kernel=1.43**2 * RBF(length_scale=16.8) + WhiteKernel(noi, vo2_14d_fwd_me`
- `2_Gaussian_HMM: n_days=1511, today_dec6_state=2: High-Load / Yellow`
- `2_Gaussian_HMM · state_profiles · 0: Peak Fitness: n=310, rhr_bpm=38.5, hrv_rmssd_ms=148, recovery_score=82.5, sleep_hrs=7.11, day_strain=5.53`
- `2_Gaussian_HMM · state_profiles · 1: Solid Base: n=504, rhr_bpm=38.9, hrv_rmssd_ms=147, recovery_score=81.7, sleep_hrs=7.25, day_strain=13.8`
- `2_Gaussian_HMM · state_profiles · 2: High-Load / Yellow: n=575, rhr_bpm=41.1, hrv_rmssd_ms=135, recovery_score=61.5, sleep_hrs=7.02, day_strain=10.9`
- `2_Gaussian_HMM · state_profiles · 3: Strain / Immune Dip: n=122, rhr_bpm=44, hrv_rmssd_ms=125, recovery_score=45.9, sleep_hrs=6.13, day_strain=10.4`
- `3_Symbolic_and_PINN: symbolic_pace_n=67, symbolic_pace_r2=0.756, symbolic_pace_mae=0.377, symbolic_intercept=9.67, pinn_banister_r2=0.019, pinn_banister_mae=2.24, pinn_tau1_fitness_days=25`

### Generated Figures

![final gp curves](figures/modeling/run_final_models__final_gp_curves.png)

![final hmm transitions](figures/modeling/run_final_models__final_hmm_transitions.png)

---

## 5 Generative AI & GAN-Family Health Models

**Module:** `fitness_health.modeling.run_genai_5` | **Status:** `success` | **Duration:** `90.2s`

WGAN-GP, Conditional Diffusion, Tabular VAE, Counterfactual Generator, and Synthetic Twin.

### Key Findings & Metrics

- `1_TimeGAN: n_real_14d_seqs=1499, n_syn_14d_seqs=500, cross_corr_frob_err=0.684, discriminative_score=0.5`
- `1_TimeGAN · lag1_acf_real: day_strain=-0.082, sleep_hrs=0.101, deep_min=0.16, hrv_rmssd_ms=0.366, rhr_bpm=0.623, recovery_score=0.193`
- `1_TimeGAN · lag1_acf_syn: day_strain=0.982, sleep_hrs=0.985, deep_min=0.989, hrv_rmssd_ms=0.981, rhr_bpm=0.989, recovery_score=0.974`
- `2_Conditional_Diffusion: n_windows=1501, test_windows=301`
- `2_Conditional_Diffusion · metrics_5d · recovery_score: median_mae=12.3, p10_p90_cov_pct=71.7, crps=8.39`
- `2_Conditional_Diffusion · metrics_5d · rhr_bpm: median_mae=1.63, p10_p90_cov_pct=75.7, crps=1.14`
- `2_Conditional_Diffusion · metrics_5d · hrv_rmssd_ms: median_mae=7.75, p10_p90_cov_pct=74.7, crps=5.47`
- `3_Counterfactual_VAE_GAN: n_days=1512, dec6_actual_recovery=54, dec6_pred_recovery=54.2, counterfactual_pred_recovery=84.2`
- `3_Counterfactual_VAE_GAN · original_dec6: day_strain=15.6, sleep_hrs=5.95, deep_min=98.1, hrv_rmssd_ms=130, rhr_bpm=45, restorative_sleep_pct=66.9`
- `3_Counterfactual_VAE_GAN · counterfactual_green: day_strain=18, sleep_hrs=5.5, deep_min=83.4, hrv_rmssd_ms=114, rhr_bpm=49.6, restorative_sleep_pct=64.7`
- `3_Counterfactual_VAE_GAN · minimal_deltas: day_strain=2.4, sleep_hrs=-0.45, deep_min=-14.7, hrv_rmssd_ms=-15.9, rhr_bpm=4.56, restorative_sleep_pct=-2.23`
- `4_WGAN_GP: n_real_runs=122, n_syn_runs=500, mean_std_wasserstein_dist=0.267, ks_pass_count=3/8`
- `4_WGAN_GP · top_5_anomalous_runs [2025-01-19]: date=2025-01-19, pace=11.4, dist_mi=4, avg_hr=155, recovery=50, critic_score=-2.6`
- `4_WGAN_GP · top_5_anomalous_runs [2026-11-28]: date=2026-11-28, pace=8.86, dist_mi=5.19, avg_hr=164, recovery=54, critic_score=-2.53`
- `4_WGAN_GP · top_5_anomalous_runs [2025-07-06]: date=2025-07-06, pace=9.87, dist_mi=4.65, avg_hr=154, recovery=51, critic_score=-2.5`
- `4_WGAN_GP · top_5_anomalous_runs [2025-08-26]: date=2025-08-26, pace=8.6, dist_mi=4.88, avg_hr=156, recovery=55, critic_score=-2.43`
- `4_WGAN_GP · top_5_anomalous_runs [2025-09-21]: date=2025-09-21, pace=8.44, dist_mi=3.96, avg_hr=159, recovery=69, critic_score=-2.34`
- `5_RealNVP_Flow: n_days=1512, test_nll_nats_per_dim=1.2, dec6_log_prob=-7.96, dec6_density_percentile=23.4`

### Generated Figures

![genai cf wgan flow](figures/modeling/run_genai_5__genai_cf_wgan_flow.png)

![genai timegan diffusion](figures/modeling/run_genai_5__genai_timegan_diffusion.png)

---

## Dynamic Health Graphs, Graphical Lasso & Node2Vec

**Module:** `fitness_health.modeling.run_graph_suite` | **Status:** `success` | **Duration:** `20.1s`

Era correlation networks, Graphical Lasso MST, Node2Vec embeddings, and Meal Graph Transformer.

### Key Findings & Metrics

- `Winter_2026 (Jan-Feb) (n=59) | Fiedler λ₂=0.717 | Density(|r|>=0.25)=0.22 (8/36) | Avg Strength=1.59`
- `Top edges: Rec↔HRV (+0.84), Strain↔Steps (+0.67), RHR↔HRV (-0.65), Rec↔RHR (-0.62)`
- `Peak_2026 (Aug-Sep) (n=61) | Fiedler λ₂=0.417 | Density(|r|>=0.25)=0.22 (8/36) | Avg Strength=1.71`
- `Top edges: Rec↔HRV (+0.92), Rec↔RHR (-0.75), RHR↔HRV (-0.71), RHR↔Resp (+0.61)`
- `Recent_2026 (Nov-Dec) (n=52) | Fiedler λ₂=0.750 | Density(|r|>=0.25)=0.31 (11/36) | Avg Strength=1.78`
- `Top edges: Rec↔HRV (+0.95), Rec↔RHR (-0.67), RHR↔HRV (-0.64), Sleep↔REM (+0.46)`
- `Winter_2026 (Jan-Feb) vs Peak_2026 (Aug-Sep): mean |Δr| = 0.151 | biggest shift: REM↔Steps (+0.17 → -0.24)`
- `Winter_2026 (Jan-Feb) vs Recent_2026 (Nov-Dec): mean |Δr| = 0.135 | biggest shift: Strain↔Steps (+0.67 → +0.24)`
- `Peak_2026 (Aug-Sep) vs Recent_2026 (Nov-Dec): mean |Δr| = 0.131 | biggest shift: Rec↔Strain (-0.13 → +0.26)`
- `2. GRAPHICAL LASSO (DIRECT PARTIAL CORRELATIONS) + MST & BETWEENNESS`
- `n=1527 complete days | optimal alpha=0.0127 | active edges=26/28 (sparsity=7.1% zeroed)`
- `Top 8 direct partial-correlation edges:`
- `Rec ↔ HRV : partial r = +0.723`
- `Sleep ↔ REM : partial r = +0.457`
- `RHR ↔ HRV : partial r = -0.370`
- `Sleep ↔ Deep : partial r = +0.324`
- `Rec ↔ Sleep : partial r = +0.276`
- `RHR ↔ REM : partial r = +0.248`

### Generated Figures

![advanced graph suite](figures/modeling/run_graph_suite__advanced_graph_suite.png)

---

## Offline RL (FQI), Diet NLP & Banister Fitness-Fatigue

**Module:** `fitness_health.modeling.run_ml_suite` | **Status:** `success` | **Duration:** `7.2s`

Fitted Q-Iteration, TF-IDF+NMF meal topics, Banister impulse-response, and anomaly detection.

### Key Findings & Metrics

- `rl_fqi: n_transitions=1499, mean_observed_q=1.96, mean_rl_policy_q=2.27`
- `rl_fqi · zone_q_comparison · Red (<34%): obs_q=3.53, rl_q=4.3`
- `rl_fqi · zone_q_comparison · Yellow (34-66%): obs_q=2.42, rl_q=2.81`
- `rl_fqi · zone_q_comparison · Green (67%+): obs_q=1.65, rl_q=1.91`
- `rl_fqi · recommended_action_mix · Red (<34%): 1: Mod/Lift (8-12)=0.824, 3: Hard (14.5+)=0.118, 0: Rest (<8)=0.059`
- `rl_fqi · recommended_action_mix · Yellow (34-66%): 1: Mod/Lift (8-12)=0.366, 3: Hard (14.5+)=0.309, 2: Aerobic (12-14.5)=0.239, 0: Rest (<8)=0.086`
- `rl_fqi · recommended_action_mix · Green (67%+): 1: Mod/Lift (8-12)=0.497, 3: Hard (14.5+)=0.218, 2: Aerobic (12-14.5)=0.179, 0: Rest (<8)=0.105`
- `nlp_macroscope: n_meals=780`
- `nlp_macroscope · topics · Topic_0: n=110, avg_kcal=124, avg_protein=4.7, avg_sodium=17, after_8pm_pct=24.5`
- `nlp_macroscope · topics · Topic_1: n=230, avg_kcal=684, avg_protein=34.2, avg_sodium=1.05e+03, after_8pm_pct=13.5`
- `nlp_macroscope · topics · Topic_2: n=254, avg_kcal=291, avg_protein=9.5, avg_sodium=289, after_8pm_pct=43.7`
- `nlp_macroscope · topics · Topic_3: n=162, avg_kcal=438, avg_protein=19.5, avg_sodium=448, after_8pm_pct=6.2`
- `nlp_macroscope · topics · Topic_4: n=24, avg_kcal=111, avg_protein=6.6, avg_sodium=89, after_8pm_pct=33.3`
- `banister_seasonal · banister: r2=0.062, tau1_fitness_days=55, tau2_fatigue_days=4`
- `banister_seasonal · seasonal_rhr_by_month: 1=41.1, 2=41.8, 3=41.2, 4=40.2, 5=39.1, 6=39.3, 7=39.1`
- `banister_seasonal · seasonal_weight_by_month: 1=184, 2=185, 3=186, 4=186, 5=190, 6=191, 7=189`
- `anomaly_changepoints: n_days_scored=1499, total_anomalies=45`
- `anomaly_changepoints · dec_6_vaccine_score [2026-12-06]: date=2026-12-06, anom_score=-0.057, anom_flag=1, rhr_bpm=45, rhr_vs_med=4, recovery_score=54`

### Generated Figures

![ml anomaly changepoints](figures/modeling/run_ml_suite__ml_anomaly_changepoints.png)

![ml banister seasonal](figures/modeling/run_ml_suite__ml_banister_seasonal.png)

![ml nlp meals](figures/modeling/run_ml_suite__ml_nlp_meals.png)

![ml rl policy](figures/modeling/run_ml_suite__ml_rl_policy.png)

---

## VAR+IRF, 1D-CNN/TCN, 2D VAE, DTW & Quantile XGB

**Module:** `fitness_health.modeling.run_remaining_5` | **Status:** `success` | **Duration:** `13.6s`

Vector autoregression, temporal CNNs, variational autoencoders, DTW clustering, and quantiles.

### Key Findings & Metrics

- `1_VAR_IRF: n_days=1510`
- `2_TCN_1DCNN: n_sequences=1488`
- `2_TCN_1DCNN · tcn_roc_auc: NextDay_YellowRed=0.577, NextDay_RHR_Spike_2bpm=0.7`
- `3_VAE_Manifold: n_days=1511`
- `3_VAE_Manifold · dec6_latent_coords [#1]: z1=0.08, z2=-2.04, recovery_score=54, rhr_bpm=45`
- `4_DTW_Clustering: n_shock_curves=65`
- `4_DTW_Clustering · shapes · Shape_0: n=63`
- `4_DTW_Clustering · shapes · Shape_1: n=1`
- `4_DTW_Clustering · shapes · Shape_2: n=1`
- `5_Quantile_XGBoost: n_runs=126, test_runs=32, median_mae_min_per_mi=0.519, p10_p90_coverage_pct=37.5, avg_band_width_min_per_mi=1.11`

### Generated Figures

![rem5 vae quantile](figures/modeling/run_remaining_5__rem5_vae_quantile.png)

![rem5 var dtw](figures/modeling/run_remaining_5__rem5_var_dtw.png)

---

## 5 Offline Reinforcement Learning Algorithms

**Module:** `fitness_health.modeling.run_rl_suite` | **Status:** `success` | **Duration:** `8.7s`

CQL, Constrained Safe RL (CMDP), 7-Day Model-Based MPC, Thompson Sampling, and Bandit policy.

### Key Findings & Metrics

- `1_CQL · policy_by_zone · Green: top_action=1: Mod/Lift (8-12)`
- `1_CQL · policy_by_zone · Green · mix: 0: Rest (<8)=0.132, 1: Mod/Lift (8-12)=0.442, 2: Aerobic (12-14.5)=0.23, 3: Hard (14.5+)=0.196`
- `1_CQL · policy_by_zone · Yellow: top_action=1: Mod/Lift (8-12)`
- `1_CQL · policy_by_zone · Yellow · mix: 0: Rest (<8)=0.097, 1: Mod/Lift (8-12)=0.341, 2: Aerobic (12-14.5)=0.259, 3: Hard (14.5+)=0.303`
- `1_CQL · policy_by_zone · Red: top_action=1: Mod/Lift (8-12)`
- `1_CQL · policy_by_zone · Red · mix: 1: Mod/Lift (8-12)=0.941, 3: Hard (14.5+)=0.059`
- `2_CMDP_Safe_RL: optimal_lambda=1`
- `2_CMDP_Safe_RL · policy_by_zone · Green: top_action=3: Hard (14.5+)`
- `2_CMDP_Safe_RL · policy_by_zone · Green · mix: 1: Mod/Lift (8-12)=0.001, 2: Aerobic (12-14.5)=0.112, 3: Hard (14.5+)=0.886`
- `2_CMDP_Safe_RL · policy_by_zone · Yellow: top_action=3: Hard (14.5+)`
- `2_CMDP_Safe_RL · policy_by_zone · Yellow · mix: 1: Mod/Lift (8-12)=0.016, 2: Aerobic (12-14.5)=0.092, 3: Hard (14.5+)=0.892`
- `2_CMDP_Safe_RL · policy_by_zone · Red: top_action=3: Hard (14.5+)`
- `2_CMDP_Safe_RL · policy_by_zone · Red · mix: 3: Hard (14.5+)=1`
- `3_Model_Based_MPC_Dec6 · Recovery_First: score=6.6`
- `3_Model_Based_MPC_Dec6 · Polarized_Build: score=6.93`
- `3_Model_Based_MPC_Dec6 · Push_Through: score=8.03`
- `3_Model_Based_MPC_Dec6 · MPC_Optimal_Search: score=8.21`
- `4_Thompson_Bandit · today_dec6_posteriors · 0: Rest (<8): mean=1.15, sd=1.38, thompson_win_prob=0.191`

### Generated Figures

![rl5 mpc 7day rollout](figures/modeling/run_rl_suite__rl5_mpc_7day_rollout.png)

![rl5 policy comparison](figures/modeling/run_rl_suite__rl5_policy_comparison.png)

---

## RNN, GRU, Delta-LSTM & LSTM Autoencoder

**Module:** `fitness_health.modeling.run_rnn_suite` | **Status:** `success` | **Duration:** `15.8s`

Sequence forecasting on stationary 14d deltas and 7d anomaly autoencoding.

### Key Findings & Metrics

- `classifiers · TaskA_YellowRed_NextDay · RNN: roc_auc=0.589, pr_auc=0.477, acc=0.584`
- `classifiers · TaskA_YellowRed_NextDay · GRU: roc_auc=0.659, pr_auc=0.528, acc=0.617`
- `classifiers · TaskA_YellowRed_NextDay · LSTM: roc_auc=0.56, pr_auc=0.446, acc=0.604`
- `classifiers · TaskB_RHR_Spike_2bpm · RNN: roc_auc=0.807, pr_auc=0.561, acc=0.705`
- `classifiers · TaskB_RHR_Spike_2bpm · GRU: roc_auc=0.801, pr_auc=0.58, acc=0.742`
- `classifiers · TaskB_RHR_Spike_2bpm · LSTM: roc_auc=0.78, pr_auc=0.563, acc=0.721`
- `lstm_autoencoder_top5 [2025-03-31]: date=2025-03-31, recon_mse=3.81`
- `lstm_autoencoder_top5 [2025-04-03]: date=2025-04-03, recon_mse=3.68`
- `lstm_autoencoder_top5 [2025-03-30]: date=2025-03-30, recon_mse=3.65`
- `lstm_autoencoder_top5 [2025-04-01]: date=2025-04-01, recon_mse=3.52`
- `lstm_autoencoder_top5 [2025-04-02]: date=2025-04-02, recon_mse=3.49`
- `lstm_autoencoder_dec4_6 [2026-12-04]: date=2026-12-04, recon_mse=0.785`
- `lstm_autoencoder_dec4_6 [2026-12-05]: date=2026-12-05, recon_mse=0.658`

### Generated Figures

![rnn lstm benchmark](figures/modeling/run_rnn_suite__rnn_lstm_benchmark.png)

---

## SOTA Foundation Models (TabPFN, Chronos, EconML)

**Module:** `fitness_health.modeling.run_sota_suite` | **Status:** `success` | **Duration:** `47.3s`

Zero-shot forecasting and foundation tabular models (requires optional [frontier] extra).

### Key Findings & Metrics

- `1_TabPFN_PreRun_Pace: error=TabPFNLicenseError: TabPFN requires a one-time lic`
- `2_Chronos_ZeroShot_RHR: backtest_30d_mae=3.95, backtest_80pct_coverage=30, fwd_day14_median=41`
- `3_Transformer_RAG · high protein homemade dinner low sodium [2026-02-17]: date=2026-02-17, sim=0.613, kcal=675, pro=40, sod=670, meal=[dinner] A high-protein homemade meal featuring br`
- `3_Transformer_RAG · high protein homemade dinner low sodium [2026-01-09]: date=2026-01-09, sim=0.541, kcal=170, pro=6, sod=0, meal=[breakfast] Lightly salted mixed nuts, lightly sal`
- `3_Transformer_RAG · high protein homemade dinner low sodium [2026-01-24]: date=2026-01-24, sim=0.524, kcal=80, pro=1, sod=0, meal=[snack] Organic sea salt 70% dark chocolate (0.5x `
- `3_Transformer_RAG · late night sweet dessert snack [2026-01-11]: date=2026-01-11, sim=0.657, kcal=65, pro=0, sod=0, meal=[snack] Smart sweets sour blast buddies (0.5x serv`
- `3_Transformer_RAG · late night sweet dessert snack [2026-04-05]: date=2026-04-05, sim=0.652, kcal=413, pro=7.5, sod=90, meal=[snack] A small dessert bowl containing chocolate `
- `3_Transformer_RAG · late night sweet dessert snack [2026-04-24]: date=2026-04-24, sim=0.646, kcal=80, pro=1, sod=80, meal=[snack] Orange (Gelatin Dessert) (1x serving)`
- `4_EconML_CausalForest: n=427, mean_cate_recovery_pct=-6.31, mean_cate_rhr_bpm=1.63`
- `4_EconML_CausalForest · today_dec6_personalized_run_effect: recovery_pct=-2.16, rhr_bpm=1.49`

### Generated Figures

![sota causal forest](figures/modeling/run_sota_suite__sota_causal_forest.png)

![sota chronos rhr](figures/modeling/run_sota_suite__sota_chronos_rhr.png)

---

## 6 XGBoost Predictive Models + SHAP

**Module:** `fitness_health.modeling.train_shap_models` | **Status:** `success` | **Duration:** `17.5s`

Trains 6 time-series-split XGBoost models (Recovery, HRV, RHR, VO2, Sleep, Strain) with SHAP.

### Key Findings & Metrics

- `1_PreRun_Pace: n=126, cv_eval_n=105, target_mean=9.78, target_std=0.85, cv_r2=0.337, cv_mae=0.544, cv_rmse=0.705`
- `2_NextDay_Recovery: n=1511, cv_eval_n=1255, target_mean=71.3, target_std=15.1, cv_r2=-0.051, cv_mae=12.6, cv_rmse=15.5`
- `3_VO2_14d_Forecast: n=2819, cv_eval_n=2345, target_mean=48.5, target_std=2.48, cv_r2=0.702, cv_mae=1.02, cv_rmse=1.42`
- `4_Sleep_Restorative_Pct: n=1511, cv_eval_n=1255, target_mean=57.1, target_std=7.65, cv_r2=-0.13, cv_mae=6.11, cv_rmse=7.81`
- `5_Latent_Peak_Regime: n=1511, cv_eval_n=1255, pos_rate=0.351, cv_roc_auc=0.576, cv_pr_auc=0.421, cv_accuracy=0.638, cv_f1=0.324`
- `5_Latent_Peak_Regime · cluster_means · 0: rhr_bpm=38.8, hrv_rmssd_ms=146, recovery_score=79`
- `5_Latent_Peak_Regime · cluster_means · 1: rhr_bpm=42.1, hrv_rmssd_ms=132, recovery_score=59.5`
- `5_Latent_Peak_Regime · cluster_means · 2: rhr_bpm=38.7, hrv_rmssd_ms=147, recovery_score=81`
- `5_Latent_Peak_Regime · cluster_means · 3: rhr_bpm=42.1, hrv_rmssd_ms=134, recovery_score=49.8`
- `6_Weight_Delta_7d: n=556, cv_eval_n=460, target_mean=-0.19, target_std=1.94, cv_r2=-0.153, cv_mae=1.52, cv_rmse=2.11`

### Generated Figures

![shap m1 pace beeswarm](figures/modeling/train_shap_models__shap_m1_pace_beeswarm.png)

![shap m1 pace scatter](figures/modeling/train_shap_models__shap_m1_pace_scatter.png)

![shap m2 recovery beeswarm](figures/modeling/train_shap_models__shap_m2_recovery_beeswarm.png)

![shap m2 recovery scatter](figures/modeling/train_shap_models__shap_m2_recovery_scatter.png)

![shap m3 vo2 beeswarm](figures/modeling/train_shap_models__shap_m3_vo2_beeswarm.png)

![shap m3 vo2 scatter](figures/modeling/train_shap_models__shap_m3_vo2_scatter.png)

![shap m4 sleep beeswarm](figures/modeling/train_shap_models__shap_m4_sleep_beeswarm.png)

![shap m4 sleep scatter](figures/modeling/train_shap_models__shap_m4_sleep_scatter.png)

![shap m5 regime beeswarm](figures/modeling/train_shap_models__shap_m5_regime_beeswarm.png)

![shap m5 regime scatter](figures/modeling/train_shap_models__shap_m5_regime_scatter.png)

![shap m6 weight beeswarm](figures/modeling/train_shap_models__shap_m6_weight_beeswarm.png)

![shap m6 weight scatter](figures/modeling/train_shap_models__shap_m6_weight_scatter.png)
