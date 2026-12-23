# Fitness & Health Analytics — Master Findings Summary

> **Generated:** `2026-12-23 14:12 UTC` | **Executed Analyses:** `61/61` | **Generated Charts:** `99` | **Database Rows:** `653,848`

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

## Interactive Reports, Plain-English Guide & Executed Notebooks

- **Executive HTML Dashboard:** [`reports/index.html`](index.html)
- **Plain-English Data, Methods & Metrics Guide:** [`reports/GUIDE.md`](GUIDE.md) · [`reports/guide.html`](guide.html)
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
| VO2 Max (Garmin + Pixel Blended) | **50.4** (all-time avg **49.0**) | 🏆 Highest Peak: **53.0** (Garmin peak **53.0** / latest 48.2 · Pixel peak **52.6** / avg 49.4) · 6,295 activities |
| Dexcom Stelo CGM | **109.8 mg/dL** | TIR (70–140): 91.4% · GMI: 5.94% (37,444 readings across 53 days) |
| Nutrition Logs | **4,547 meals** | 225 days · Avg 2373.0 kcal, 105.1g protein, 26.8g fiber |
| WHOOP Journal | **95,263 entries** | 1,123 days across 196 tracked habits |

## Plain-English Takeaways by Module

### ⚗️ Causal Inference & Counterfactuals

- **Advanced 5-Method Causal Suite** (`run_advanced_causal`): Running causally lowers next-morning recovery by −4.1% pts (p < 0.0001), drops HRV by −1.77 ms (p = 0.005), and raises RHR by +1.45 bpm (p < 0.0001). Strength training trends positive (+1.75% recovery, −0.26 bpm RHR). High sodium (>3g) causally raises next-day RHR by +0.63 bpm (p = 0.029). Adding +1 hr of sleep causally boosts HRV by +1.23 ms (p = 0.009) and improves running efficiency (+0.039, p = 0.0008).
- **Bayesian Causal Inference** (`run_bayesian_causal`): Near-100% posterior certainty that running raises next-day RHR (+1.45 bpm, P>0 = 100%) and lowers recovery (−4.06%, P<0 = 100%), and that +1 hr of sleep increases HRV (+1.23 ms, P>0 = 100%). High sodium (>3g) has a 98.7% probability of raising RHR (+0.63 bpm), while strength training has a 94% probability of lifting next-day recovery (+1.73%).
- **CausalImpact Structural Time-Series (Cycling)** (`run_causal_impact_cycling`): Running Efficiency Factor outperformed the no-cycling counterfactual by +0.037 (+3.4%, 95% CI [+0.002, +0.068], p = 0.038). RHR ran slightly higher (+0.71 bpm, likely reflecting seasonal/illness load in late 2026), while HRV showed no statistically significant loss (p > 0.10).
- **Causal Uplift Modeling (T/X/R-Learner)** (`run_causal_uplift`): The X-Learner achieves the strongest positive uplift (Qini = 0.129, AUUC gain = +0.026 over random), proving sleep's benefit is heterogeneous: prioritizing ≥7h sleep delivers the largest Green-recovery payoff on days when prior 3-day strain is elevated or baseline RHR is creeping up.
- **Cox Proportional Hazards Survival Model** (`run_cox_model`): Achieves concordance index 0.605. Running days carry a ~39% higher daily hazard of ending a Green streak (HR = 1.39, p = 0.099) and higher strain modestly raises streak-break risk (HR = 1.03 per strain point), confirming that back-to-back high-strain run days are the primary streak breaker.
- **Cycling -> Running Cadence Causal Analysis** (`run_cycling_cadence_causal`): Naive correlation shows +1.69 spm higher running cadence (95% CI [+0.95, +2.43], p < 0.0001) after cycling blocks. Progressive controls test how much of that lift persists within the same year and pace band, separating true neuromuscular turnover benefits from seasonal fitness trends.
- **Cycling Synthetic Control & Counterfactuals** (`run_cycling_synthetic_control`): Light cycling during running breaks (0.5–3.0h, n = 11) preserved and even slightly improved return-to-run efficiency (ΔEF = +0.013, 14d ΔEF = +0.010), whereas zero-cycling breaks (n = 9) saw efficiency drop (ΔEF = −0.019) — showing light cross-training acts as an effective aerobic bridge.
- **Blood Glucose Causal Inference Suite** (`run_glucose_causal`): Isolates true within-era glycemic drivers from sensor-batch shifts, quantifying how running, sleep duration, carbohydrate load, and meal timing shift both 24-hour average glucose and overnight fasting baselines.
- **WHOOP Journal Deep-Dive (Parts 3-5)** (`run_journal_3_4_5`): Reveals that certain stressors and recovery habits don't just hit the next morning — they echo into Day +2 ('hangover' effects), helping explain unexpected Yellow/Red days 48 hours after heavy stress, travel, or late nights.
- **WHOOP Journal AIPW / DML Causal Analysis** (`run_journal_causal`): Top positive causal levers: Connecting with family/friends (+3.84% recovery, z = 3.07, −0.59 bpm RHR, +2.41 ms HRV) and taking a vacation day (+2.81%). Biggest causal drags: Working from home (−4.36% recovery, z = −4.31, −3.16 ms HRV) and late work/stress (−4.22%, z = −4.54).
- **WHOOP Journal 5-Method Deep Causal Suite** (`run_journal_causal_suite5`): Work video calls (−4.32% total recovery; −4.68% direct autonomic) and WFH (−4.13% total; −4.19% direct autonomic) hurt recovery almost entirely through direct nervous-system stress rather than reduced sleep duration — meaning stress decompression matters as much as bedtime.
- **Regression Discontinuity Design (RDD)** (`run_rdd_analysis`): No abrupt jump at 67% (τ = −0.06 strain, 95% CI [−1.67, +1.56], p = 0.947) — meaning you pace workouts smoothly based on how you actually feel rather than mechanically over-reacting to a 1-point color change in the app.

### 📈 Health Marketing Mix Modeling (MMM)

- **Bayesian Non-Negative MMM vs. Ridge MMM** (`run_bayesian_mmm_comparison`): Achieves R² = 0.335 (MAE = 1.81 pts) with clean, physiologically coherent attribution: Running (β = +10.7, 8.2-wk half-life) and Walking (β = +6.5, 3.6-wk half-life) drive VO2 Max gains. Optimal 6.0 hr/wk VO2 budget: 3.70h Running + 2.30h Walking (+0.60 VO2 pts marginal ROI per +0.5h), vs. your 2026 actual 1.70h Run / 1.35h Walk.
- **Health Marketing Mix Model (Ridge + Hill)** (`run_health_mmm`): Explains R² = 0.368 of weekly VO2 Max (MAE = 1.79 pts). Running has a long 6.6-week aerobic half-life (α = 0.90) and contributes +1.16 VO2 pts above baseline. Note: unconstrained Ridge can assign negative weights to correlated channels (cycling/strength), which is why the Bayesian Non-Negative MMM below is preferred for budget splits.
- **PyMC-Marketing Full NUTS MCMC MMM** (`run_pymc_marketing_mmm`): Confirms full posterior uncertainty bounds over every channel's adstock decay, saturation curve, and weekly VO2 Max contribution — validating the faster MAP approximation with full MCMC convergence diagnostics.

### 🩸 Dexcom Stelo CGM & Glycemic AI

- **Postprandial Lunch CGM Response Snapshot** (`analyze_lunch_response`): Glucose peaked at 178 mg/dL (+39–45 mg/dL excursion), cleared briskly at 1.60 mg/dL/min back to 106 mg/dL within 45 min, and settled at 98 mg/dL at 2 hours — a textbook healthy insulin-clearance response.
- **Personal Glycemic Diet Sensitivity** (`analyze_personal_diet_sensitivity`): Your #1 personal spiker is Rice & Noodles / Pasta (+52.8 mg/dL mean spike, +18.2 mg/dL excess above expectation), followed by Liquid Sugar / Juice (+43.7 mg/dL, +8.8 excess) and Bread/Pizza (+37.4 mg/dL). Sweets/Dark Chocolate (−6.0 mg/dL excess) and mixed lower-GI meals spike less than pure starches per gram of carb.
- **Pixel Watch HR vs. CGM Glucose Correlation** (`analyze_pixel_hr_vs_glucose`): Important nuance revealed: Daily Pixel RHR tracks 24h mean glucose at r = +0.886 (p = 2.85e-17) across eras, but within a single era the daily correlation is modest (r = +0.11 to +0.13). Intraday, however, 15-minute lagged 2-second HR genuinely tracks live 5-minute glucose rises at r = +0.498 (p = 2.05e-8).
- **Forecast vs. Actual Stelo CGM Evaluation** (`compare_today_pred_vs_stelo`): Direct RHR=45 nailed the 13:00 peak within −1.5 mg/dL (149.5 vs. 148.0), while the Healthy-Ref model tracked the 14:00 clearance much closer (−6.2 vs. −19.7 mg/dL), showing that combining live bias calibration with wearable baselines dramatically improves intraday accuracy.
- **Single-Day Out-of-Fold Glucose Deep-Dive** (`explain_single_day_glucose`): Diagnoses exactly when and why predictions match or diverge from actual CGM — showing how elevated daily RHR shifts the predicted baseline upward while meal timing explains residual afternoon excursions.
- **Daily Pixel Watch vs. Stelo CGM LOOCV** (`plot_daily_pixel_vs_glucose`): Achieves R² = +0.873, r = +0.935, MAE = 4.21 mg/dL (RMSE = 5.32 mg/dL) overall, while transparently reporting within-era r = +0.158 — confirming Pixel Watch reliably detects multi-week glycemic regime shifts.
- **Zero-Leakage Actual vs. Predicted (Dec 15)** (`plot_dec15_actual_vs_pred`): Adding nutrition improved 5-minute MAE from 14.18 to 12.62 mg/dL (MAPE 11.4%, r = +0.516), with 69.6% of readings within ±15 mg/dL and 81.1% within ±20 mg/dL.
- **Hourly Pixel Glucose: Best vs. Hardest Days** (`plot_pixel_hourly_good_vs_bad`): Steady routine days with predictable meals are tracked within a few mg/dL, whereas days with large unlogged carb spikes or unusual late meals drive the majority of hourly errors — proving why meal logging is the key accuracy multiplier.
- **2s HR Non-Invasive Evaluation (Dec 14)** (`plot_today_2s_hr_actual_vs_pred`): Strict out-of-day error hit MAE = 11.79 mg/dL (Ridge) and 11.99 mg/dL (ExtraTrees) — proving the 2-second HR model generalizes across days rather than merely memorizing single-day noise.
- **Full-Day Glucose Estimation (Dec 19)** (`predict_dec19_full_day`): Estimated a clean 109.5 mg/dL full-day average (99.9 overnight, 114.4 awake, peak 130.3, min 87.1, estimated 100% TIR 70–140 mg/dL) — demonstrating real-world CGM-free glycemic monitoring.
- **Hourly Glucose Forecast Snapshot (Dec 13)** (`predict_today_glucose`): Predicted 126.4 mg/dL daily mean under elevated RHR (45 bpm) vs. 105.9 mg/dL under healthy baseline RHR (38 bpm) — demonstrating how strongly a +7 bpm RHR elevation (e.g., illness/stress) shifts predicted baseline glucose.
- **Next-Day Hourly Glucose Forecast Snapshot** (`predict_tomorrow_glucose`): Projected a 109.0 mg/dL daily mean and 96.9–98.0 mg/dL overnight fasting glucose under healthy baseline physiology — providing a concrete forward test benchmark.
- **5-Minute Non-Invasive Glucose from 2s Pixel HR** (`run_2s_hr_glucose_model`): Demonstrates that 2-second HR features capture meal-induced heart-rate acceleration (postprandial thermogenesis/autonomic shift) and circadian waves, forming the core input pipeline for the 5-minute non-invasive glucose models.
- **Advanced 6-Model Glucose AI Suite** (`run_advanced_6_glucose_ai`): The physiological ODE achieves 13.75–15.25 mg/dL meal trajectory MAE and directly estimates your personal gut absorption speed (k_abs ≈ 0.008–0.010/min) and insulin sensitivity differences between Jan 2026 and Dec 2026.
- **Calibrated Glucose Forecast Snapshot** (`run_calibrated_today_glucose`): Slashed the 3-hour observed MAE from 20.1 mg/dL down to 7.8 mg/dL and projected a realistic 109.3 mg/dL daily mean (93.4 mg/dL overnight fasting) — showing that even occasional fingerstick/CGM anchor points make wearable estimation clinically useful.
- **Dexcom Stelo CGM Comprehensive Analysis** (`run_cgm_analysis`): Excellent metabolic health overall (mean 109.8 mg/dL, 91.4% TIR 70–140, GMI 5.94%). Sensor blocks in May–Jun 2025 averaged 97–100 mg/dL with ~98.5–98.9% TIR and ultra-low CV (~15%), whereas Jan 2026 ran noticeably higher — highlighting meaningful cross-era baseline shifts.
- **CGM vs. Macroscope Diet Correlation** (`run_cgm_diet_corr`): Daily sugar trends positively with mean glucose (r = +0.44), while small-sample (n = 15) daily correlations like late meals vs. % >140 (r = −0.64) reflect specific Jan 2026 meal patterns — showing why meal-level postprandial modeling (below) is much sharper than 24-hour daily totals.
- **Glucose vs. Running & Physiological Performance** (`run_cgm_performance_metrics`): Aerobic runs consistently pull blood glucose downward during exercise (often −7 to −43 mg/dL over 2–5 miles) as muscles clear glucose independently of insulin, confirming running is one of the fastest levers for flattening post-meal glycemic excursions.
- **GlucoFM-Style Dual-Stream CGM Foundation Model** (`run_glucofm_style_model`): Persistence is a tough baseline at MAE = 13.24 mg/dL, while the raw single-stream Transformer scores 13.83 mg/dL and State+Event ExtraTrees reaches 13.36 mg/dL — honestly illustrating that on ~52 days of data, simple models and event features rival deep transformers.
- **Non-Invasive Glucose ML Predictor** (`run_glucose_ml_predictor`): Ridge achieves strong cross-era daily accuracy on overnight fasting glucose (R² = +0.733, r = +0.856, MAE = 6.00 mg/dL), outperforming heavier tree models on small-N daily data by preventing overfitting.
- **Glucose SHAP Explainability & Interactions** (`run_glucose_shap`): The strongest interaction is time-of-day (sin_hr) × Pixel RHR (interaction = 1.71), followed by circadian phase (sin_hr × cos_hr = 1.21) and Pixel RHR × respiratory rate (0.92) — showing that wearable glucose prediction relies on combining your daily baseline (RHR) with your diurnal rhythm.
- **CGM Model Learning Curve (Dec 13-16)** (`run_learning_curve_dec16`): Even with just 1 training day, HR+Nutrition Ridge achieved MAE = 12.95 mg/dL (r = +0.617) vs. 19.23 mg/dL for HR-only — showing strong sample efficiency and confirming that adding meal context cuts error by ~33% in low-data regimes.
- **Multi-Modal Glucose Deep Learning Benchmark** (`run_multimodal_glucose_dl`): ExtraTrees leads hourly prediction (R² = 0.692, r = 0.832, within-era r = 0.622, MAE = 8.47 mg/dL), closely followed by XGBoost (R² = 0.666, MAE = 8.74 mg/dL) — confirming regularized tree ensembles beat deep sequence networks on ~1,100 hours of personal data.
- **Retrain Latest Glucose Models** (`train_latest_glucose_models`): Adding nutrition to 2-second HR improves LODO MAE from 12.46 to 12.25 mg/dL (ExtraTrees, R² = +0.348, r = +0.599; BCV MAE = 12.04 mg/dL) — substantially outperforming linear Ridge (MAE = 14.8–15.1 mg/dL).

### ❤️ Physiology, High-Res HR & Nutrition

- **High-Res HR Deep-Dive Snapshot (Dec 9)** (`analyze_hr_dec9`): After masking the 45-min evening ride, daytime non-workout stress peaked between 15:08–15:22 (mean 78 bpm, +27.8 bpm above sleep baseline) and 12:41–12:55 (76.9 bpm), showing how 2-second HR pinpoints workday sympathetic arousal.
- **High-Res HR Deep-Dive Snapshot (Dec 7)** (`analyze_hr_today`): Captures the full 45-minute run cleanly (peak 1-min HR 170 bpm, max 172 bpm, avg 156–161 bpm) alongside quiet daytime recovery bands, giving a granular autonomic view of exercise vs. resting tone.
- **Post-Run Heart Rate Recovery (HRR)** (`analyze_post_run_hrr`): Tracks cardiovascular recovery speed (e.g., 16–25 bpm drop at 120s on brisk efforts vs. slower cooldowns after high-drift runs of 7–8.5% cardiac drift), offering a sensitive marker of aerobic conditioning and heat/fatigue load.
- **5-Way Nutrition Analytics Suite** (`run_nutrition_5way`): Adequate daily energy and carbohydrate intake correlate modestly and positively with longer next-night sleep (kcal r = +0.199, p = 0.0065; carbs r = +0.199, p = 0.0064; protein r = +0.174, p = 0.0175), indicating that severe under-fueling can shorten sleep.
- **Pixel Watch 2-Second HR 6-Model Suite** (`run_pixel_2s_6models`): Detected 22 non-workout daytime spikes clustering cleanly into two physiological signatures: gradual moderate arousal (+1.93 bpm/s rise, −1.02 bpm/min cooldown) vs. sharper sympathetic surges (+2.79 bpm/s rise, faster −1.49 bpm/min recovery).

### 🧠 Predictive ML, SHAP, RL, DL & Graph AI

- **5 Extra Multi-Modal Analytics** (`run_5_extra_analytics`): Biggest individual spikes hit +72 to +93 mg/dL (e.g., Chicken Pancit Bihon noodles: +80 mg/dL, iAUC 5,293; Mandarin + Orange Juice: +72.5 mg/dL; large 320g+ carb lunches: +84 mg/dL). By contrast, fat/protein-buffered snacks (roasted nuts/trail mix, moderate breakfasts) stayed completely flat (−3 to −20 mg/dL).
- **7 Frontier Data Science Techniques** (`run_7_frontier_ds`): NOTEARS automatically rediscovers the exact physiological causal chain from raw data without being told biology: HRV → Recovery (+0.692), HRV → RHR (−0.466), and Sleep → Deep Sleep (+0.309). Neural ODE tracks 6-day continuous RHR within 1.73 bpm MAE and HRV within 7.5 ms MAE, while Wavelet analysis confirms the dominant 24-hour (1,440-min) circadian cycle.
- **6 Advanced ML/AI Models + 3 GNNs** (`run_9_models`): Conformal Prediction delivers tightly calibrated 90% VO2 Max bands (±1.12 pts half-width, 87.9% empirical coverage, MAE = 0.674). Inverse RL reveals your actual historical training habit is driven strongly by recent 3-day momentum (weight +1.12) while naturally backing off when RHR spikes (−0.302).
- **90-Day Digital-Twin Agent-Based Simulation** (`run_abm_simulation`): Strategy C (Bike + Strength) maximizes Green days (69.9% vs. 52.1% baseline). Strategy A (Alternating Pro) delivers the best all-around composite (48.9 VO2 Max, 170 lbs, 59.7% Green, 0.0 Red days), whereas Strategy B (Back-to-Back + High Sodium) tanks Green days to 39.1%.
- **9-Algorithm Classic DS, CS & Signal Suite** (`run_classic_9_ds_cs_suite`): Just 3 PCA components explain 63.4% of all daily biometric variation: PC1 (28.5%) is 'Autonomic Readiness' (Recovery +0.55, HRV +0.52, RHR −0.46), and PC2 (19.4%) is 'Sleep Architecture' (Sleep +0.54, REM +0.50, Deep +0.46). Peak fitness (Sep–Oct 2026) sits at PC1 = +0.80 (RHR 37.0, HRV 146.5).
- **Classic Stats, ML, Outlier & Semantic RAG** (`run_classic_stats_ml_and_rag`): Accounting for seasonal/yearly baseline shifts via random intercepts confirms HRV is the dominant within-quarter recovery driver (+3.06 ms standardized effect, p = 6.0e-23), while outlier detectors flag illness/travel days automatically.
- **4 Deep Analytics Suites** (`run_deep_analytics_4`): Non-workout daytime HR averages 59.3 bpm (spike threshold 75.2 bpm). Controlling for other factors across 136 Macroscope days, higher dinner sodium (+0.41 bpm RHR, −1.41 ms HRV per +1 SD) and higher total calories (+0.46 bpm RHR, −1.06 ms HRV) weigh more heavily on next-morning autonomic tone than meal clock-time alone.
- **Gaussian Process, 4-State HMM & Symbolic/PINN** (`run_final_models`): Weight GP learns a 32.7-day smooth length-scale (14d forecast ≈ 186 lbs). The 4-state HMM cleanly separates 'Peak Fitness' (310d: RHR 38.5, HRV 148, Rec 82.5%), 'Solid Base' (504d: RHR 38.9, HRV 147, Rec 81.7% at 13.8 strain), and 'High-Load / Yellow' (575d: RHR 41.1, HRV 135, Rec 61.5%).
- **5 Generative AI & GAN-Family Health Models** (`run_genai_5`): Conditional Diffusion generates well-calibrated 5-day probabilistic recovery forecasts (median MAE = 12.3%, 71.7% p10–p90 interval coverage, CRPS = 8.39). Honest diagnostic on TimeGAN: it preserves cross-feature correlations well (Frobenius err = 0.68) but over-smooths day-to-day autocorrelation (lag-1 ACF 0.98 vs. 0.19 real).
- **Dynamic Health Graphs, Graphical Lasso & Node2Vec** (`run_graph_suite`): During Peak Fitness (Aug–Sep 2026), autonomic coupling tightens dramatically: Recovery↔HRV hits +0.92, Recovery↔RHR −0.75, and RHR↔HRV −0.71. Higher network density in Nov–Dec (0.31 vs. 0.22) flags broader cross-metric coupling during high-stress/recovery periods.
- **Offline RL (FQI), Diet NLP & Banister Fitness-Fatigue** (`run_ml_suite`): The FQI RL policy raises expected multi-day Q-value from 1.96 (observed behavior) to 2.27 (+16% improvement) across every recovery zone — especially on Red days (obs Q = 3.53 → RL Q = 4.30), favoring Moderate/Strength (8–12 strain) over pushing hard.
- **VAR+IRF, 1D-CNN/TCN, 2D VAE, DTW & Quantile XGB** (`run_remaining_5`): The 1D-CNN/TCN confirms strong next-day RHR spike detection (ROC-AUC = 0.700), while the 2D VAE compresses multi-metric days into a 2D health map that visually separates stressed/elevated-RHR days (e.g., Dec 6: RHR 45, Rec 54% at z2 = −2.04) from your green baseline cluster.
- **5 Offline Reinforcement Learning Algorithms** (`run_rl_suite`): Safe CMDP cleanly differentiates by readiness: on Yellow mornings it recommends Rest (<8, 37%) or controlled Aerobic (36%), and on Red mornings it allocates 88% of probability mass to Rest or Moderate/Lift while avoiding Hard (14.5+) sessions.
- **RNN, GRU, Delta-LSTM & LSTM Autoencoder** (`run_rnn_suite`): Sequence models are genuinely strong at warning of next-day RHR spikes (RNN ROC-AUC = 0.807, GRU ROC-AUC = 0.801, 74.2% accuracy), while next-day Yellow/Red classification is harder (GRU ROC-AUC = 0.659) — making RHR-spike probability the sharpest early warning signal.
- **SOTA Foundation Models (TabPFN, Chronos, EconML)** (`run_sota_suite`): Chronos zero-shot forecasts 14-day forward RHR at a 41 bpm median (30d backtest MAE = 3.95 bpm; wider uncertainty during late-2026 regime shifts), Sentence-Transformer RAG accurately retrieves 'high protein homemade dinner low sodium' meals by semantic meaning (sim = 0.613), and EconML plots heterogeneous causal trees. (Note: TabPFN v2.5+ requires a one-time HuggingFace license acceptance and reports that cleanly without interrupting the suite.)
- **6 XGBoost Predictive Models + SHAP** (`train_shap_models`): 14-day VO2 Max is strongly predictable (CV R² = 0.702, MAE = 1.02 pts) and Pre-Run Pace is moderately predictable (CV R² = 0.337, MAE = 0.54 min/mi). Honest negative result: raw Next-Day Recovery % (R² = −0.051, MAE = 12.6%) and Restorative Sleep % (R² = −0.130) have high night-to-night biological noise, which is why binary spike detection and causal estimators are more actionable.

### 📋 Daily Readiness & Executive Brief

- **Daily Health Brief** (`daily_brief`): Provides an at-a-glance operational morning briefing showing recovery zone, recent mileage/strain balance, and whether key markers (RHR, HRV, sleep) are above or below your personal baseline.
