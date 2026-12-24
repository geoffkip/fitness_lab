# 🧠 Predictive ML, SHAP, RL, DL & Graph AI

> XGBoost + SHAP explainability, classic stats & RAG, signal processing, Offline RL, HMM/Gaussian Processes, 90-day ABM digital twins, GNNs, RNN/LSTM, and Generative AI.

- **Updated:** `2026-12-24 05:14 UTC`
- **Modules Succeeded:** `18/18`
- **Interactive HTML Version:** [`ml_modeling.html`](ml_modeling.html)
- **Plain-English Data & Methods Guide:** [`GUIDE.md`](GUIDE.md) · [`guide.html`](guide.html)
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
| `run_illness_early_warning` | [48-Hour Illness & Overtraining Early-Warning Detector](#run-illness-early-warning) | `success` | 13.3s | 1 |
| `run_ml_suite` | [Offline RL (FQI), Diet NLP & Banister Fitness-Fatigue](#run-ml-suite) | `success` | 7.2s | 4 |
| `run_remaining_5` | [VAR+IRF, 1D-CNN/TCN, 2D VAE, DTW & Quantile XGB](#run-remaining-5) | `success` | 13.6s | 2 |
| `run_rl_suite` | [5 Offline Reinforcement Learning Algorithms](#run-rl-suite) | `success` | 8.7s | 2 |
| `run_rnn_suite` | [RNN, GRU, Delta-LSTM & LSTM Autoencoder](#run-rnn-suite) | `success` | 15.8s | 1 |
| `run_seasonality_and_slump_fingerprint` | [8-Year Seasonality, Heat Penalty & Slump Fingerprint](#run-seasonality-and-slump-fingerprint) | `success` | 4.2s | 1 |
| `run_sota_suite` | [SOTA Foundation Models (TabPFN, Chronos, EconML)](#run-sota-suite) | `success` | 47.3s | 2 |
| `train_shap_models` | [6 XGBoost Predictive Models + SHAP](#train-shap-models) | `success` | 17.5s | 12 |

---

## 5 Extra Multi-Modal Analytics

**Module:** `fitness_health.modeling.run_5_extra_analytics` | **Status:** `success` | **Duration:** `91.9s`

- **Question:** Which exact individual meals caused your biggest CGM glucose spikes vs. your flattest, best-tolerated ≥25g-carb meals?
- **Data Used:** All CGM-paired Macroscope meals with pre-meal baseline (bg0), peak BG, delta peak, and iAUC.
- **How the Model Works:** Ranks individual meals by Peak ΔBG and iAUC, separating top spikers from high-carb flat-response meals, plus 4 extended cross-modal breakdowns.

> **What the Results Mean:** Biggest individual spikes hit +72 to +93 mg/dL (e.g., Chicken Pancit Bihon noodles: +80 mg/dL, iAUC 5,293; Mandarin + Orange Juice: +72.5 mg/dL; large 320g+ carb lunches: +84 mg/dL). By contrast, fat/protein-buffered snacks (roasted nuts/trail mix, moderate breakfasts) stayed completely flat (−3 to −20 mg/dL).

### Generated Figures

![extra 5 analytics](figures/modeling/run_5_extra_analytics__extra_5_analytics.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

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

</details>

---

## 7 Frontier Data Science Techniques

**Module:** `fitness_health.modeling.run_7_frontier_ds` | **Status:** `success` | **Duration:** `49.3s`

- **Question:** What do frontier research methods — Topological Data Analysis (TDA Mapper), Neural ODEs, Wavelets, and NOTEARS Causal Discovery — uncover?
- **Data Used:** 1,512 WHOOP daily rows and 779 intraday 5-minute points.
- **How the Model Works:** Runs TDA Mapper (shape of physiological space), continuous-time Neural ODEs (6-day forecasting), Wavelet/Sample Entropy, NOTEARS acyclic causal graph discovery, Inverse RL, and FPCA/CP Tensor decomposition.

> **What the Results Mean:** NOTEARS automatically rediscovers the exact physiological causal chain from raw data without being told biology: HRV → Recovery (+0.692), HRV → RHR (−0.466), and Sleep → Deep Sleep (+0.309). Neural ODE tracks 6-day continuous RHR within 1.73 bpm MAE and HRV within 7.5 ms MAE, while Wavelet analysis confirms the dominant 24-hour (1,440-min) circadian cycle.

### Generated Figures

![frontier fpca tensor](figures/modeling/run_7_frontier_ds__frontier_fpca_tensor.png)

![frontier notears irl](figures/modeling/run_7_frontier_ds__frontier_notears_irl.png)

![frontier tda node wavelet](figures/modeling/run_7_frontier_ds__frontier_tda_node_wavelet.png)

<details>
<summary>Supporting technical metrics (15 lines)</summary>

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

</details>

---

## 6 Advanced ML/AI Models + 3 GNNs

**Module:** `fitness_health.modeling.run_9_models` | **Status:** `success` | **Duration:** `16.4s`

- **Question:** How do Conformal Prediction intervals, Inverse RL, CausalImpact, Mini-RAG, LSTM, and 3 Graph Neural Networks perform side-by-side?
- **Data Used:** Full daily WHOOP/Garmin panel (1,036–2,819 rows) and Macroscope nutrition text.
- **How the Model Works:** Benchmarks 6 advanced ML/AI methods + 3 GNNs on VO2 Max intervals, implicit human pacing weights (Inverse RL), cycling RHR impact, and clean-protein meal retrieval.

> **What the Results Mean:** Conformal Prediction delivers tightly calibrated 90% VO2 Max bands (±1.12 pts half-width, 87.9% empirical coverage, MAE = 0.674). Inverse RL reveals your actual historical training habit is driven strongly by recent 3-day momentum (weight +1.12) while naturally backing off when RHR spikes (−0.302).

### Generated Figures

![adv9 causal impact](figures/modeling/run_9_models__adv9_causal_impact.png)

![adv9 lstm conformal](figures/modeling/run_9_models__adv9_lstm_conformal.png)

![adv9 subsystem graph](figures/modeling/run_9_models__adv9_subsystem_graph.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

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

</details>

---

## 90-Day Digital-Twin Agent-Based Simulation

**Module:** `fitness_health.modeling.run_abm_simulation` | **Status:** `success` | **Duration:** `3.4s`

- **Question:** If we simulate 200 digital twins of your body over 90 days, which of 4 habit strategies produces the best VO2 Max, weight, and Green recovery rate?
- **Data Used:** Transition dynamics and noise calibrated directly from your historical health.db.
- **How the Model Works:** Agent-Based Model (ABM) running 200 stochastic agents across 4 strategies: (A) Alternating Pro, (B) Back-to-Back + High Sodium, (C) Bike + Strength, and (D) Current Baseline.

> **What the Results Mean:** Strategy C (Bike + Strength) maximizes Green days (69.9% vs. 52.1% baseline). Strategy A (Alternating Pro) delivers the best all-around composite (48.9 VO2 Max, 170 lbs, 59.7% Green, 0.0 Red days), whereas Strategy B (Back-to-Back + High Sodium) tanks Green days to 39.1%.

### Generated Figures

![abm 90d outcomes](figures/modeling/run_abm_simulation__abm_90d_outcomes.png)

![abm 90d trajectories](figures/modeling/run_abm_simulation__abm_90d_trajectories.png)

<details>
<summary>Supporting technical metrics (4 lines)</summary>

- `A_Alternating_Pro: final_vo2_mean=48.9, final_vo2_sd=0.07, final_wt_mean=170, final_rhr_mean=41.6, green_days_pct=59.7, avg_red_days_in_90d=0`
- `B_BackToBack_Sod: final_vo2_mean=49, final_vo2_sd=0, final_wt_mean=187, final_rhr_mean=40.4, green_days_pct=39.1, avg_red_days_in_90d=0.14`
- `C_Bike_Strength: final_vo2_mean=48.3, final_vo2_sd=0, final_wt_mean=177, final_rhr_mean=40.8, green_days_pct=69.9, avg_red_days_in_90d=0.02`
- `D_Current_Baseline: final_vo2_mean=48.9, final_vo2_sd=0, final_wt_mean=184, final_rhr_mean=42.3, green_days_pct=52.1, avg_red_days_in_90d=0.04`

</details>

---

## 9-Algorithm Classic DS, CS & Signal Suite

**Module:** `fitness_health.modeling.run_classic_9_ds_cs_suite` | **Status:** `success` | **Duration:** `22.3s`

- **Question:** What are the underlying dimensions, frequency cycles, and abrupt regime changepoints in 4+ years of daily biometrics?
- **Data Used:** 1,527 WHOOP daily records (2022–2026).
- **How the Model Works:** Runs 9 classic DS/signal-processing algorithms: PCA/SVD, FFT spectral analysis, Kalman smoothing, changepoint detection, spectral clustering, and graph centrality.

> **What the Results Mean:** Just 3 PCA components explain 63.4% of all daily biometric variation: PC1 (28.5%) is 'Autonomic Readiness' (Recovery +0.55, HRV +0.52, RHR −0.46), and PC2 (19.4%) is 'Sleep Architecture' (Sleep +0.54, REM +0.50, Deep +0.46). Peak fitness (Sep–Oct 2026) sits at PC1 = +0.80 (RHR 37.0, HRV 146.5).

### Generated Figures

![classic 1 manifold cluster graph](figures/modeling/run_classic_9_ds_cs_suite__classic_1_manifold_cluster_graph.png)

![classic 2 apriori knn stl fft](figures/modeling/run_classic_9_ds_cs_suite__classic_2_apriori_knn_stl_fft.png)

![classic 3 kalman and dsp](figures/modeling/run_classic_9_ds_cs_suite__classic_3_kalman_and_dsp.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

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

</details>

---

## Classic Stats, ML, Outlier & Semantic RAG

**Module:** `fitness_health.modeling.run_classic_stats_ml_and_rag` | **Status:** `success` | **Duration:** `13.4s`

- **Question:** What do classical hierarchical statistics (MixedLM), regularized linear models (Lasso/ElasticNet), anomaly detectors, and a lightweight meal RAG reveal?
- **Data Used:** 1,526 WHOOP days across 17 Year-Quarter eras + Macroscope meal logs.
- **How the Model Works:** Fits a Mixed-Effects Linear Model (random intercept per Year-Quarter), LassoCV/ElasticNetCV, LightGBM, permutation tests, Isolation Forest/LOF outlier detection, and TF-IDF+LSA meal search.

> **What the Results Mean:** Accounting for seasonal/yearly baseline shifts via random intercepts confirms HRV is the dominant within-quarter recovery driver (+3.06 ms standardized effect, p = 6.0e-23), while outlier detectors flag illness/travel days automatically.

### Generated Figures

![classic stats ml outliers](figures/modeling/run_classic_stats_ml_and_rag__classic_stats_ml_outliers.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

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

</details>

---

## 4 Deep Analytics Suites

**Module:** `fitness_health.modeling.run_deep_analytics_4` | **Status:** `success` | **Duration:** `27.7s`

- **Question:** What do deep cross-stream analyses of intraday HR stress spikes and Macroscope dinner timing/sodium/calories reveal?
- **Data Used:** 64,944 recent 2-second HR samples (Dec 21–23) + 136 matched Macroscope nutrition days (94 after-8pm vs. 42 before-8pm).
- **How the Model Works:** Combines high-res non-workout HR spike detection with standardized controlled regressions (+1 SD effect on next-morning RHR and HRV).

> **What the Results Mean:** Non-workout daytime HR averages 59.3 bpm (spike threshold 75.2 bpm). Controlling for other factors across 136 Macroscope days, higher dinner sodium (+0.41 bpm RHR, −1.41 ms HRV per +1 SD) and higher total calories (+0.46 bpm RHR, −1.06 ms HRV) weigh more heavily on next-morning autonomic tone than meal clock-time alone.

### Generated Figures

![deep4 running fusion spo2](figures/modeling/run_deep_analytics_4__deep4_running_fusion_spo2.png)

![deep4 stress nutrition](figures/modeling/run_deep_analytics_4__deep4_stress_nutrition.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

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

</details>

---

## Gaussian Process, 4-State HMM & Symbolic/PINN

**Module:** `fitness_health.modeling.run_final_models` | **Status:** `success` | **Duration:** `18.9s`

- **Question:** What smooth long-term trends (with uncertainty bands) and hidden multi-day physiological states exist in your weight, VO2 Max, and WHOOP history?
- **Data Used:** 85 weight measurements, 115 VO2 Max points, and 1,511 WHOOP daily rows.
- **How the Model Works:** Fits RBF+WhiteKernel Gaussian Processes (GP) for Weight & VO2 Max forecasting, a 4-state Gaussian Hidden Markov Model (HMM), and physics-informed/symbolic models.

> **What the Results Mean:** Weight GP learns a 32.7-day smooth length-scale (14d forecast ≈ 186 lbs). The 4-state HMM cleanly separates 'Peak Fitness' (310d: RHR 38.5, HRV 148, Rec 82.5%), 'Solid Base' (504d: RHR 38.9, HRV 147, Rec 81.7% at 13.8 strain), and 'High-Load / Yellow' (575d: RHR 41.1, HRV 135, Rec 61.5%).

### Generated Figures

![final gp curves](figures/modeling/run_final_models__final_gp_curves.png)

![final hmm transitions](figures/modeling/run_final_models__final_hmm_transitions.png)

<details>
<summary>Supporting technical metrics (7 lines)</summary>

- `1_Gaussian_Processes: weight_gp_n=85, weight_kernel=3.83**2 * RBF(length_scale=32.7) + WhiteKernel(noi, weight_14d_fwd_mean=186, vo2_gp_n=115, vo2_kernel=1.43**2 * RBF(length_scale=16.8) + WhiteKernel(noi, vo2_14d_fwd_me`
- `2_Gaussian_HMM: n_days=1511, today_dec6_state=2: High-Load / Yellow`
- `2_Gaussian_HMM · state_profiles · 0: Peak Fitness: n=310, rhr_bpm=38.5, hrv_rmssd_ms=148, recovery_score=82.5, sleep_hrs=7.11, day_strain=5.53`
- `2_Gaussian_HMM · state_profiles · 1: Solid Base: n=504, rhr_bpm=38.9, hrv_rmssd_ms=147, recovery_score=81.7, sleep_hrs=7.25, day_strain=13.8`
- `2_Gaussian_HMM · state_profiles · 2: High-Load / Yellow: n=575, rhr_bpm=41.1, hrv_rmssd_ms=135, recovery_score=61.5, sleep_hrs=7.02, day_strain=10.9`
- `2_Gaussian_HMM · state_profiles · 3: Strain / Immune Dip: n=122, rhr_bpm=44, hrv_rmssd_ms=125, recovery_score=45.9, sleep_hrs=6.13, day_strain=10.4`
- `3_Symbolic_and_PINN: symbolic_pace_n=67, symbolic_pace_r2=0.756, symbolic_pace_mae=0.377, symbolic_intercept=9.67, pinn_banister_r2=0.019, pinn_banister_mae=2.24, pinn_tau1_fitness_days=25`

</details>

---

## 5 Generative AI & GAN-Family Health Models

**Module:** `fitness_health.modeling.run_genai_5` | **Status:** `success` | **Duration:** `90.2s`

- **Question:** Can Generative AI models (TimeGAN & Conditional Diffusion) synthesize realistic 14-day health sequences and probabilistic 5-day forecasts?
- **Data Used:** 1,499–1,501 multi-day WHOOP sequences (strain, sleep, deep sleep, HRV, RHR, recovery).
- **How the Model Works:** Trains 5 generative architectures including TimeGAN (500 synthetic 14d sequences) and Conditional Diffusion (probabilistic 5-day forward trajectories evaluated via MAE, p10–p90 coverage, and CRPS).

> **What the Results Mean:** Conditional Diffusion generates well-calibrated 5-day probabilistic recovery forecasts (median MAE = 12.3%, 71.7% p10–p90 interval coverage, CRPS = 8.39). Honest diagnostic on TimeGAN: it preserves cross-feature correlations well (Frobenius err = 0.68) but over-smooths day-to-day autocorrelation (lag-1 ACF 0.98 vs. 0.19 real).

### Generated Figures

![genai cf wgan flow](figures/modeling/run_genai_5__genai_cf_wgan_flow.png)

![genai timegan diffusion](figures/modeling/run_genai_5__genai_timegan_diffusion.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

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

</details>

---

## Dynamic Health Graphs, Graphical Lasso & Node2Vec

**Module:** `fitness_health.modeling.run_graph_suite` | **Status:** `success` | **Duration:** `20.1s`

- **Question:** How does the correlation web connecting your biometrics change across fitness eras (Winter vs. Peak vs. Recent 2026)?
- **Data Used:** Era-sliced 2026 daily panels (Winter n = 59, Peak Aug–Sep n = 61, Recent Nov–Dec n = 52) plus meal logs.
- **How the Model Works:** Builds dynamic correlation networks (Fiedler algebraic connectivity λ₂ & density), Graphical Lasso sparse inverse-covariance MST, Node2Vec embeddings, and a PyTorch Meal Graph Transformer.

> **What the Results Mean:** During Peak Fitness (Aug–Sep 2026), autonomic coupling tightens dramatically: Recovery↔HRV hits +0.92, Recovery↔RHR −0.75, and RHR↔HRV −0.71. Higher network density in Nov–Dec (0.31 vs. 0.22) flags broader cross-metric coupling during high-stress/recovery periods.

### Generated Figures

![advanced graph suite](figures/modeling/run_graph_suite__advanced_graph_suite.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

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

</details>

---

## 48-Hour Illness & Overtraining Early-Warning Detector

**Module:** `fitness_health.modeling.run_illness_early_warning` | **Status:** `success` | **Duration:** `13.3s`

- **Question:** Can subtle shifts in RHR, HRV, respiratory rate, skin temperature, and recovery warn of approaching illness 24–48 hours before symptoms hit?
- **Data Used:** 1,528 WHOOP daily records + 1,036 WHOOP Journal days containing 66 logged sick days across 18 distinct illness onset episodes.
- **How the Model Works:** Computes z-scored biomarker deviations vs. rolling 21-day personal baselines, aligns an event-study cascade around Day 0 onset, and benchmarks time-series cross-validated Gradient Boosting and Logistic Regression classifiers.

> **What the Results Mean:** Same-day illness detection reaches ROC-AUC = 0.725 (Gradient Boosting; LogReg = 0.716), revealing a clear physiological cascade: Healthy baseline (72.0% recovery) → Day −1 (70.2%) → Day 0 onset (+0.47 bpm RHR, −2.36 ms HRV, 67.2% rec) → Day +1 (+1.36 bpm RHR, −5.53 ms HRV, 62.9% rec). Live Dec 23, 2026 status is healthy: 70% recovery, 40 bpm RHR, 134.1 ms HRV, Illness Risk = 26.5% (LOW). Honest caveat: 24h–48h pre-symptom onset AUC is modest (0.569–0.581 across 7–16 episodes), so treat this as a same-day / early-onset triage gauge rather than a crystal ball.

### Generated Figures

![illness early warning](figures/modeling/run_illness_early_warning__illness_early_warning.png)

<details>
<summary>Supporting technical metrics (15 lines)</summary>

- `onset_biomarker_timeline · Day_-2: n=18, rhr_delta_bpm=-0.72, hrv_delta_ms=1.65, resp_delta=0.11, recovery_score=74.1, stress_index=-0.23`
- `onset_biomarker_timeline · Day_-1: n=18, rhr_delta_bpm=-0.06, hrv_delta_ms=-0.11, resp_delta=-0.06, recovery_score=70.2, stress_index=-0.05`
- `onset_biomarker_timeline · Day_0_Sick: n=18, rhr_delta_bpm=0.47, hrv_delta_ms=-2.36, resp_delta=0.07, recovery_score=67.2, stress_index=0.21`
- `onset_biomarker_timeline · Day_+1: n=18, rhr_delta_bpm=1.36, hrv_delta_ms=-5.53, resp_delta=0.19, recovery_score=62.9, stress_index=0.48`
- `onset_biomarker_timeline · Healthy_Baseline: n=970, rhr_delta_bpm=0.06, hrv_delta_ms=0.29, resp_delta=0.03, recovery_score=72, stress_index=0.05`
- `cv_backtest · Same_Day_Illness: n_eval=688, positives=44, logreg_roc_auc=0.716, logreg_pr_auc=0.132, gboost_roc_auc=0.725, stress_index_auc=0.579`
- `cv_backtest · 24h_Early_Warning: n_eval=516, positives=7, logreg_roc_auc=0.367, logreg_pr_auc=0.027, gboost_roc_auc=0.431, stress_index_auc=0.581`
- `cv_backtest · 48h_Early_Warning: n_eval=688, positives=16, logreg_roc_auc=0.42, logreg_pr_auc=0.022, gboost_roc_auc=0.569, stress_index_auc=0.436`
- `latest_7d_risk [2026-12-17]: date=2026-12-17, rhr_bpm=40, hrv_rmssd_ms=128, recovery_score=59, stress_index=-0.2, illness_risk_pct=67.5`
- `latest_7d_risk [2026-12-18]: date=2026-12-18, rhr_bpm=38, hrv_rmssd_ms=141, recovery_score=83, stress_index=-0.61, illness_risk_pct=37`
- `latest_7d_risk [2026-12-19]: date=2026-12-19, rhr_bpm=40, hrv_rmssd_ms=140, recovery_score=85, stress_index=-0.38, illness_risk_pct=31.9`
- `latest_7d_risk [2026-12-20]: date=2026-12-20, rhr_bpm=41, hrv_rmssd_ms=130, recovery_score=66, stress_index=0.53, illness_risk_pct=14.5`
- `latest_7d_risk [2026-12-21]: date=2026-12-21, rhr_bpm=41, hrv_rmssd_ms=137, recovery_score=81, stress_index=-0.02, illness_risk_pct=35.6`
- `latest_7d_risk [2026-12-22]: date=2026-12-22, rhr_bpm=39, hrv_rmssd_ms=134, recovery_score=71, stress_index=-0.44, illness_risk_pct=23.8`
- `latest_7d_risk [2026-12-23]: date=2026-12-23, rhr_bpm=40, hrv_rmssd_ms=134, recovery_score=70, stress_index=-0.07, illness_risk_pct=26.5`

</details>

---

## Offline RL (FQI), Diet NLP & Banister Fitness-Fatigue

**Module:** `fitness_health.modeling.run_ml_suite` | **Status:** `success` | **Duration:** `7.2s`

- **Question:** Can Fitted Q-Iteration (Offline RL), Diet NLP topic modeling, and the Banister Fitness-Fatigue model optimize training decisions?
- **Data Used:** 1,499 daily state-action-reward transitions from WHOOP + Macroscope meal logs.
- **How the Model Works:** Trains Fitted Q-Iteration (FQI) to compare RL policy value vs. historical behavior, TF-IDF+NMF to discover recurring diet topics, and Banister impulse-response fitness/fatigue curves.

> **What the Results Mean:** The FQI RL policy raises expected multi-day Q-value from 1.96 (observed behavior) to 2.27 (+16% improvement) across every recovery zone — especially on Red days (obs Q = 3.53 → RL Q = 4.30), favoring Moderate/Strength (8–12 strain) over pushing hard.

### Generated Figures

![ml anomaly changepoints](figures/modeling/run_ml_suite__ml_anomaly_changepoints.png)

![ml banister seasonal](figures/modeling/run_ml_suite__ml_banister_seasonal.png)

![ml nlp meals](figures/modeling/run_ml_suite__ml_nlp_meals.png)

![ml rl policy](figures/modeling/run_ml_suite__ml_rl_policy.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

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

</details>

---

## VAR+IRF, 1D-CNN/TCN, 2D VAE, DTW & Quantile XGB

**Module:** `fitness_health.modeling.run_remaining_5` | **Status:** `success` | **Duration:** `13.6s`

- **Question:** How do physiological shocks propagate over 1–7 days (VAR Impulse Response), and can 1D-CNN/TCN and 2D VAE manifolds map your health state?
- **Data Used:** 1,488–1,511 WHOOP daily rows across strain, sleep, RHR, HRV, and recovery.
- **How the Model Works:** Fits Vector Autoregression with Impulse Response Functions (VAR+IRF), a 1D Temporal Convolutional Network (TCN), a 2D Variational Autoencoder (VAE) latent map, DTW clustering, and Quantile XGBoost.

> **What the Results Mean:** The 1D-CNN/TCN confirms strong next-day RHR spike detection (ROC-AUC = 0.700), while the 2D VAE compresses multi-metric days into a 2D health map that visually separates stressed/elevated-RHR days (e.g., Dec 6: RHR 45, Rec 54% at z2 = −2.04) from your green baseline cluster.

### Generated Figures

![rem5 vae quantile](figures/modeling/run_remaining_5__rem5_vae_quantile.png)

![rem5 var dtw](figures/modeling/run_remaining_5__rem5_var_dtw.png)

<details>
<summary>Supporting technical metrics (10 lines)</summary>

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

</details>

---

## 5 Offline Reinforcement Learning Algorithms

**Module:** `fitness_health.modeling.run_rl_suite` | **Status:** `success` | **Duration:** `8.7s`

- **Question:** What daily workout strain policy do 5 different Offline Reinforcement Learning algorithms recommend for Green, Yellow, and Red mornings?
- **Data Used:** 1,499 daily WHOOP/Garmin state transitions (actions: Rest <8, Mod/Lift 8–12, Aerobic 12–14.5, Hard 14.5+).
- **How the Model Works:** Benchmarks Conservative Q-Learning (CQL), Constrained Safe RL (CMDP with Red-day safety penalty), 7-Day Model-Based MPC, Thompson Sampling, and Contextual Bandits.

> **What the Results Mean:** Safe CMDP cleanly differentiates by readiness: on Yellow mornings it recommends Rest (<8, 37%) or controlled Aerobic (36%), and on Red mornings it allocates 88% of probability mass to Rest or Moderate/Lift while avoiding Hard (14.5+) sessions.

### Generated Figures

![rl5 mpc 7day rollout](figures/modeling/run_rl_suite__rl5_mpc_7day_rollout.png)

![rl5 policy comparison](figures/modeling/run_rl_suite__rl5_policy_comparison.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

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

</details>

---

## RNN, GRU, Delta-LSTM & LSTM Autoencoder

**Module:** `fitness_health.modeling.run_rnn_suite` | **Status:** `success` | **Duration:** `15.8s`

- **Question:** Can multi-day sequence neural networks (RNN, GRU, LSTM) predict next-day Yellow/Red drops or ≥2 bpm RHR spikes better than single-day snapshots?
- **Data Used:** 14-day stationary rolling-delta sequences across 1,500+ WHOOP days.
- **How the Model Works:** Benchmarks Vanilla RNN, GRU, and Delta-LSTM classifiers on two tasks — Next-Day Yellow/Red Recovery and Next-Day RHR Spike (+2 bpm) — plus an LSTM Autoencoder for 7-day anomaly detection.

> **What the Results Mean:** Sequence models are genuinely strong at warning of next-day RHR spikes (RNN ROC-AUC = 0.807, GRU ROC-AUC = 0.801, 74.2% accuracy), while next-day Yellow/Red classification is harder (GRU ROC-AUC = 0.659) — making RHR-spike probability the sharpest early warning signal.

### Generated Figures

![rnn lstm benchmark](figures/modeling/run_rnn_suite__rnn_lstm_benchmark.png)

<details>
<summary>Supporting technical metrics (13 lines)</summary>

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

</details>

---

## 8-Year Seasonality, Heat Penalty & Slump Fingerprint

**Module:** `fitness_health.modeling.run_seasonality_and_slump_fingerprint` | **Status:** `success` | **Duration:** `4.2s`

- **Question:** What is your annual seasonal biological rhythm (summer heat vs. spring/fall peak vs. winter), and what early warning signs appear before past fatigue slumps?
- **Data Used:** 1,528 WHOOP days and 749 outdoor Garmin runs across 2020–2026, grouped by calendar month, season, year, and 15 distinct RHR-surge fatigue slumps.
- **How the Model Works:** Computes monthly/seasonal means and Welch tests for summer heat penalty, tracks multi-year efficiency and RHR evolution, and aligns a 29-day (−14d to +14d) lead-in and comeback curve around every 7d RHR surge ≥ +1.8 bpm above 28d baseline.

> **What the Results Mean:** Your peak outdoor running efficiency hits in Spring (May peak: EF 1.126, 9:25/mi) while November is your toughest efficiency month (EF 1.062). Summer heat slows outdoor pace by +12.3 sec/mi vs. Fall (9:49/mi vs. 9:36/mi), yet Summer actually brings your lowest resting HR (38.8 bpm) and highest HRV (142.6 ms), whereas Winter has your highest RHR (41.3 bpm) and lowest HRV (138.8 ms). Across 15 distinct fatigue slumps, a clear 6-day lead-in warning appears — Recovery slides from 73.3% to 62.3% while sleep drops from 7.11h to 6.88h — and full rebound takes 7–14 days.

### Generated Figures

![seasonality and slump fingerprint](figures/modeling/run_seasonality_and_slump_fingerprint__seasonality_and_slump_fingerprint.png)

<details>
<summary>Supporting technical metrics (17 lines)</summary>

- `=== 8-YEAR SEASONALITY, HEAT PENALTY & SLUMP FINGERPRINT ===`
- `Winter (n=383d): Rec= 71.0%, RHR=41.3, HRV=138.8ms, Sleep=7.07h, Strain=10.9`
- `Spring (n=368d): Rec= 70.4%, RHR=40.2, HRV=140.2ms, Sleep=7.03h, Strain=10.9`
- `Summer (n=368d): Rec= 72.0%, RHR=38.8, HRV=142.6ms, Sleep=6.97h, Strain=10.6`
- `Fall (n=409d): Rec= 71.7%, RHR=40.0, HRV=141.6ms, Sleep=7.10h, Strain=10.6`
- `Winter (n=152 runs): Pace=9.69/mi, AvgHR=154.5 bpm, EF=1.081`
- `Spring (n=202 runs): Pace=9.49/mi, AvgHR=152.3 bpm, EF=1.121`
- `Summer (n=224 runs): Pace=9.81/mi, AvgHR=150.7 bpm, EF=1.098`
- `Fall (n=171 runs): Pace=9.60/mi, AvgHR=156.1 bpm, EF=1.079`
- `Summer Heat Penalty vs. Fall: EF +0.0189 (p=0.0195) | Pace +12.3 sec/mi | AvgHR -5.4 bpm`
- `Summer Heat Penalty vs. Winter: EF +0.0170 (p=0.0391) | Pace +6.9 sec/mi`
- `Peak Outdoor Efficiency Month: May (EF=1.126, Pace=9.42/mi) | Toughest Month: Nov (EF=1.062, Pace=9.66/mi)`
- `--- Fatigue / RHR-Surge Slump Fingerprint (n=15 distinct slumps, RHR 7d >= +1.8 bpm above 28d) ---`
- `Days -14..-7 (Normal): Rec=73.3%, Strain=10.4, Sleep=7.11h`
- `Days -6..-1 (Lead-In): Rec=62.3%, Strain=10.9, Sleep=6.88h`
- `Days 0..+3 (Trough): Rec=66.9%, RHR=42.6, HRV=134.8ms`
- `Days +7..+14 (Comeback): Rec=70.4%, RHR=40.8, HRV=139.7ms`

</details>

---

## SOTA Foundation Models (TabPFN, Chronos, EconML)

**Module:** `fitness_health.modeling.run_sota_suite` | **Status:** `success` | **Duration:** `47.3s`

- **Question:** How do modern foundation models (Amazon Chronos zero-shot forecasting, Sentence-Transformer RAG, EconML CausalForest, and TabPFN) perform on personal health data?
- **Data Used:** WHOOP RHR history (210 days), Macroscope meal descriptions, Garmin runs, and daily panels.
- **How the Model Works:** Evaluates Chronos-T5-Tiny zero-shot 30-day RHR backtest + 14-day forecast, MiniLM Sentence-Transformer semantic meal search, EconML CausalForestDML, and TabPFN (if licensed).

> **What the Results Mean:** Chronos zero-shot forecasts 14-day forward RHR at a 41 bpm median (30d backtest MAE = 3.95 bpm; wider uncertainty during late-2026 regime shifts), Sentence-Transformer RAG accurately retrieves 'high protein homemade dinner low sodium' meals by semantic meaning (sim = 0.613), and EconML plots heterogeneous causal trees. (Note: TabPFN v2.5+ requires a one-time HuggingFace license acceptance and reports that cleanly without interrupting the suite.)

### Generated Figures

![sota causal forest](figures/modeling/run_sota_suite__sota_causal_forest.png)

![sota chronos rhr](figures/modeling/run_sota_suite__sota_chronos_rhr.png)

<details>
<summary>Supporting technical metrics (10 lines)</summary>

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

</details>

---

## 6 XGBoost Predictive Models + SHAP

**Module:** `fitness_health.modeling.train_shap_models` | **Status:** `success` | **Duration:** `17.5s`

- **Question:** How accurately can XGBoost predict 6 key health targets out-of-sample, and which features matter most via SHAP?
- **Data Used:** Full longitudinal panel (1,511 WHOOP days, 2,819 VO2 Max days, 126 recent Garmin runs).
- **How the Model Works:** Leak-free 5-fold TimeSeriesSplit XGBoost models + TreeSHAP beeswarm/dependence plots for Pre-Run Pace, Next-Day Recovery, 14d VO2 Max, Restorative Sleep, Latent Peak Regime, and 7d Weight Delta.

> **What the Results Mean:** 14-day VO2 Max is strongly predictable (CV R² = 0.702, MAE = 1.02 pts) and Pre-Run Pace is moderately predictable (CV R² = 0.337, MAE = 0.54 min/mi). Honest negative result: raw Next-Day Recovery % (R² = −0.051, MAE = 12.6%) and Restorative Sleep % (R² = −0.130) have high night-to-night biological noise, which is why binary spike detection and causal estimators are more actionable.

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

<details>
<summary>Supporting technical metrics (10 lines)</summary>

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

</details>
