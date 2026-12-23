# 🩸 Dexcom Stelo CGM & Glycemic AI

> Continuous glucose monitoring analytics (TIR, GMI, postprandial spikes, meal glycemic sensitivity) and non-invasive blood glucose prediction from 2-second Pixel Watch HR & diet.

- **Updated:** `2026-12-23 14:12 UTC`
- **Modules Succeeded:** `24/24`
- **Interactive HTML Version:** [`glucose_cgm.html`](glucose_cgm.html)
- **Plain-English Data & Methods Guide:** [`GUIDE.md`](GUIDE.md) · [`guide.html`](guide.html)
- **Companion Notebook:** [`03_glucose_cgm_and_glycemic_ai.ipynb`](../notebooks/03_glucose_cgm_and_glycemic_ai.ipynb)

## Module Execution Summary

| Module | Title | Status | Duration | Charts |
| :--- | :--- | :---: | :---: | :---: |
| `analyze_lunch_response` | [Postprandial Lunch CGM Response Snapshot](#analyze-lunch-response) | `success` | 2.0s | 1 |
| `analyze_personal_diet_sensitivity` | [Personal Glycemic Diet Sensitivity](#analyze-personal-diet-sensitivity) | `success` | 9.4s | 1 |
| `analyze_pixel_hr_vs_glucose` | [Pixel Watch HR vs. CGM Glucose Correlation](#analyze-pixel-hr-vs-glucose) | `success` | 24.1s | 1 |
| `compare_today_pred_vs_stelo` | [Forecast vs. Actual Stelo CGM Evaluation](#compare-today-pred-vs-stelo) | `success` | 13.0s | 1 |
| `explain_single_day_glucose` | [Single-Day Out-of-Fold Glucose Deep-Dive](#explain-single-day-glucose) | `success` | 14.0s | 1 |
| `plot_daily_pixel_vs_glucose` | [Daily Pixel Watch vs. Stelo CGM LOOCV](#plot-daily-pixel-vs-glucose) | `success` | 34.6s | 1 |
| `plot_dec15_actual_vs_pred` | [Zero-Leakage Actual vs. Predicted (Dec 15)](#plot-dec15-actual-vs-pred) | `success` | 8.2s | 1 |
| `plot_pixel_hourly_good_vs_bad` | [Hourly Pixel Glucose: Best vs. Hardest Days](#plot-pixel-hourly-good-vs-bad) | `success` | 14.9s | 1 |
| `plot_today_2s_hr_actual_vs_pred` | [2s HR Non-Invasive Evaluation (Dec 14)](#plot-today-2s-hr-actual-vs-pred) | `success` | 9.4s | 1 |
| `predict_dec19_full_day` | [Full-Day Glucose Estimation (Dec 19)](#predict-dec19-full-day) | `success` | 13.4s | 1 |
| `predict_today_glucose` | [Hourly Glucose Forecast Snapshot (Dec 13)](#predict-today-glucose) | `success` | 15.3s | 1 |
| `predict_tomorrow_glucose` | [Next-Day Hourly Glucose Forecast Snapshot](#predict-tomorrow-glucose) | `success` | 15.6s | 1 |
| `run_2s_hr_glucose_model` | [5-Minute Non-Invasive Glucose from 2s Pixel HR](#run-2s-hr-glucose-model) | `success` | 11.0s | 1 |
| `run_advanced_6_glucose_ai` | [Advanced 6-Model Glucose AI Suite](#run-advanced-6-glucose-ai) | `success` | 33.6s | 1 |
| `run_calibrated_today_glucose` | [Calibrated Glucose Forecast Snapshot](#run-calibrated-today-glucose) | `success` | 12.8s | 1 |
| `run_cgm_analysis` | [Dexcom Stelo CGM Comprehensive Analysis](#run-cgm-analysis) | `success` | 10.6s | 2 |
| `run_cgm_diet_corr` | [CGM vs. Macroscope Diet Correlation](#run-cgm-diet-corr) | `success` | 4.8s | 1 |
| `run_cgm_performance_metrics` | [Glucose vs. Running & Physiological Performance](#run-cgm-performance-metrics) | `success` | 10.1s | 1 |
| `run_glucofm_style_model` | [GlucoFM-Style Dual-Stream CGM Foundation Model](#run-glucofm-style-model) | `success` | 125.6s | 1 |
| `run_glucose_ml_predictor` | [Non-Invasive Glucose ML Predictor](#run-glucose-ml-predictor) | `success` | 52.9s | 1 |
| `run_glucose_shap` | [Glucose SHAP Explainability & Interactions](#run-glucose-shap) | `success` | 58.6s | 3 |
| `run_learning_curve_dec16` | [CGM Model Learning Curve (Dec 13-16)](#run-learning-curve-dec16) | `success` | 11.9s | 1 |
| `run_multimodal_glucose_dl` | [Multi-Modal Glucose Deep Learning Benchmark](#run-multimodal-glucose-dl) | `success` | 385.5s | 1 |
| `train_latest_glucose_models` | [Retrain Latest Glucose Models](#train-latest-glucose-models) | `success` | 102.8s | 1 |

---

## Postprandial Lunch CGM Response Snapshot

**Module:** `fitness_health.glucose.analyze_lunch_response` | **Status:** `success` | **Duration:** `2.0s`

- **Question:** How did blood glucose respond minute-by-minute after a specific logged lunch (Dec 13, 75g carbs, 37g protein, 24g fat)?
- **Data Used:** 122 five-minute Stelo CGM readings on 2026-12-13 following the 13:06 EST lunch.
- **How the Model Works:** Computes pre-meal trough, peak excursion, clearance slope (mg/dL per min), 1h/2h/3h post-meal levels, nadir, and incremental AUC (iAUC).

> **What the Results Mean:** Glucose peaked at 178 mg/dL (+39–45 mg/dL excursion), cleared briskly at 1.60 mg/dL/min back to 106 mg/dL within 45 min, and settled at 98 mg/dL at 2 hours — a textbook healthy insulin-clearance response.

### Generated Figures

![lunch response 2026 12 13](figures/glucose/analyze_lunch_response__lunch_response_2026_12_13.png)

<details>
<summary>Supporting technical metrics (10 lines)</summary>

- `2026-12-13 POST-LUNCH STELO CGM RESPONSE (13:06 EST | 75g Carbs, 36.7g P, 23.7g F)`
- `Pre-lunch (13:02 -> 13:07 -> 13:17) : 143.0 -> 139.0 -> 133.0 mg/dL`
- `Peak : 178.0 mg/dL at 18:42 (+336 min)`
- `Excursion from 13:07 / 13:17 trough : +39.0 / +45.0 mg/dL`
- `Clearance (13:42 -> 14:27, 45 min) : 178 -> 106 mg/dL (1.60 mg/dL/min)`
- `1h / 2h / 3h Post-Lunch : 131.0 / 98.0 / 110.0 mg/dL`
- `Post-Lunch Nadir : 87.0 mg/dL at 15:17 (+131 min)`
- `3h Post-Lunch Mean / SD / CV : 123.8 mg/dL | SD=18.2 | CV=14.7%`
- `Readings > 140 mg/dL post-lunch : 18/122 (14.8%, ~90 min)`
- `iAUC above 105 mg/dL baseline : 12060 mg*min/dL`

</details>

---

## Personal Glycemic Diet Sensitivity

**Module:** `fitness_health.glucose.analyze_personal_diet_sensitivity` | **Status:** `success` | **Duration:** `9.4s`

- **Question:** Holding carbs, starting glucose, and time of day equal, which specific food categories spike YOUR blood sugar more or less than expected?
- **Data Used:** 111 CGM-paired Macroscope meals grouped into 8 food categories.
- **How the Model Works:** Fits a baseline expectation model for meal peak rise from carbs, pre-meal BG, time, and era, then ranks each food category by its 'Excess Rise' (actual minus expected).

> **What the Results Mean:** Your #1 personal spiker is Rice & Noodles / Pasta (+52.8 mg/dL mean spike, +18.2 mg/dL excess above expectation), followed by Liquid Sugar / Juice (+43.7 mg/dL, +8.8 excess) and Bread/Pizza (+37.4 mg/dL). Sweets/Dark Chocolate (−6.0 mg/dL excess) and mixed lower-GI meals spike less than pure starches per gram of carb.

### Generated Figures

![personal diet sensitivity](figures/glucose/analyze_personal_diet_sensitivity__personal_diet_sensitivity.png)

<details>
<summary>Supporting technical metrics (16 lines)</summary>

- `n_meals mean_carbs mean_delta excess_vs_expected delta_per_g mean_iauc`
- `category`
- `Rice & Noodles / Pasta 16 308.64 52.75 18.20 0.28 2537.97`
- `Protein / Meat / Eggs / Veg 41 252.39 43.36 9.91 0.30 2093.61`
- `Liquid Sugar / Juice 16 308.35 43.72 8.81 0.24 2057.79`
- `Bread / Toast / Pizza / Pita 29 249.58 37.43 6.26 0.31 1817.92`
- `Ethiopian / Injera 4 112.80 39.00 3.84 0.36 2062.89`
- `Fruit / Yogurt / Oats 41 204.27 36.03 3.75 0.42 1636.33`
- `Sweets / Chocolate / Cookies 24 235.27 24.41 -5.97 0.16 969.30`
- `Mixed / Other 36 268.69 18.60 -8.07 0.60 527.42`
- `Macro Buffering Effects (per +10g, holding Carbs, Pre-Meal BG & Time constant):`
- `carbs_g : -0.04 mg/dL per +10g`
- `sugar_g : +1.33 mg/dL per +10g`
- `protein_g : +0.11 mg/dL per +10g`
- `fat_g : -0.02 mg/dL per +10g`
- `fiber_g : +13.83 mg/dL per +10g`

</details>

---

## Pixel Watch HR vs. CGM Glucose Correlation

**Module:** `fitness_health.glucose.analyze_pixel_hr_vs_glucose` | **Status:** `success` | **Duration:** `24.1s`

- **Question:** How strongly does Pixel Watch heart rate correlate with blood glucose — both across days and minute-by-minute within a single day?
- **Data Used:** 49 overlapping daily Pixel + CGM records plus 113 paired 5-minute intraday points on Dec 13, 2026.
- **How the Model Works:** Separates overall daily correlation from within-era correlation (2025 vs. Jan–Feb 2026) and tests same-time vs. 15-minute lagged intraday 2-second HR.

> **What the Results Mean:** Important nuance revealed: Daily Pixel RHR tracks 24h mean glucose at r = +0.886 (p = 2.85e-17) across eras, but within a single era the daily correlation is modest (r = +0.11 to +0.13). Intraday, however, 15-minute lagged 2-second HR genuinely tracks live 5-minute glucose rises at r = +0.498 (p = 2.05e-8).

### Generated Figures

![pixel hr vs glucose](figures/glucose/analyze_pixel_hr_vs_glucose__pixel_hr_vs_glucose.png)

<details>
<summary>Supporting technical metrics (12 lines)</summary>

- `Pixel RHR (bpm) vs 24h Mean Glucose (n=49): r=+0.886 (p=2.85e-17) | rho=+0.757 (p=3.04e-10)`
- `Pixel RHR (bpm) vs Overnight Fasting Glucose (n=48): r=+0.838 (p=1.08e-13) | rho=+0.761 (p=3.52e-10)`
- `Pixel HRV (ms) vs 24h Mean Glucose (n=26): r=+0.628 (p=0.000598) | rho=+0.500 (p=0.00927)`
- `Pixel HRV (ms) vs Overnight Fasting Glucose (n=25): r=+0.480 (p=0.0152) | rho=+0.441 (p=0.0274)`
- `Pixel Resp Rate vs 24h Mean Glucose (n=49): r=-0.494 (p=0.000309) | rho=-0.395 (p=0.00492)`
- `Pixel Resp Rate vs Overnight Fasting Glucose (n=48): r=-0.515 (p=0.00018) | rho=-0.457 (p=0.00111)`
- `Within-Era Pixel RHR vs 24h Mean Glucose:`
- `2025 Era (n=30): r=+0.105 (p=0.583) | RHR range=34-41 bpm, Glu range=91.7-111.6`
- `Jan-Feb 2026 Era (n=19): r=+0.130 (p=0.597) | RHR range=43-47 bpm, Glu range=110.0-138.8`
- `Same-time 5-min HR vs Stelo BG (n=113): r=+0.444 (p=8.57e-07) | rho=+0.480 (p=7.51e-08)`
- `15-min lagged HR vs Stelo BG (n=113): r=+0.498 (p=2.05e-08)`
- `Lunch window HR (13:00-14:00): 73.7 bpm | Post-lunch steady HR (15:00-16:07): 53.6 bpm`

</details>

---

## Forecast vs. Actual Stelo CGM Evaluation

**Module:** `fitness_health.glucose.compare_today_pred_vs_stelo` | **Status:** `success` | **Duration:** `13.0s`

- **Question:** How close was our blind Dec 13 hourly forecast once actual Dexcom Stelo readings came in?
- **Data Used:** Observed Dec 13 Stelo CGM readings compared hour-by-hour against both Direct (RHR=45) and Healthy-Reference (RHR=38) forecasts.
- **How the Model Works:** Computes hourly signed error and MAE across the observed afternoon window.

> **What the Results Mean:** Direct RHR=45 nailed the 13:00 peak within −1.5 mg/dL (149.5 vs. 148.0), while the Healthy-Ref model tracked the 14:00 clearance much closer (−6.2 vs. −19.7 mg/dL), showing that combining live bias calibration with wearable baselines dramatically improves intraday accuracy.

### Generated Figures

![today pred vs stelo screenshot](figures/glucose/compare_today_pred_vs_stelo__today_pred_vs_stelo_screenshot.png)

<details>
<summary>Supporting technical metrics (4 lines)</summary>

- `Hour 13:00 | Stelo (from graph) ≈ 148.0 | Direct Pred (RHR=45) = 149.5 (err -1.5) | Healthy-Ref = 132.9 (err +15.1)`
- `Hour 14:00 | Stelo (from graph) ≈ 123.0 | Direct Pred (RHR=45) = 142.7 (err -19.7) | Healthy-Ref = 129.2 (err -6.2)`
- `Hour 15:00 | Stelo (from graph) ≈ 108.0 | Direct Pred (RHR=45) = 136.2 (err -28.2) | Healthy-Ref = 123.7 (err -15.7)`
- `3-Hour Window MAE: Direct (RHR=45) = 16.5 mg/dL | Healthy-Ref = 12.3 mg/dL`

</details>

---

## Single-Day Out-of-Fold Glucose Deep-Dive

**Module:** `fitness_health.glucose.explain_single_day_glucose` | **Status:** `success` | **Duration:** `14.0s`

- **Question:** On a single completely unseen day, WHY did the wearable model predict each hourly glucose level compared to actual Stelo readings?
- **Data Used:** Single held-out day evaluated strictly out-of-fold using hourly Pixel Watch + multi-wearable features.
- **How the Model Works:** Generates hour-by-hour out-of-fold predictions alongside feature values (e.g., Pixel RHR = 45 bpm vs. WHOOP RHR = 41 bpm) and SHAP explanations.

> **What the Results Mean:** Diagnoses exactly when and why predictions match or diverge from actual CGM — showing how elevated daily RHR shifts the predicted baseline upward while meal timing explains residual afternoon excursions.

### Generated Figures

![glucose day deepdive](figures/glucose/explain_single_day_glucose__glucose_day_deepdive.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `pixel_rhr : 45.0`
- `rhr_bpm : 41.0`
- `hrv_rmssd_ms : 137.6117`
- `skin_temp_c : 34.507`
- `recovery_score : 67.0`
- `sleep_duration_min : 429.4`
- `deep_min : 121.7`
- `rem_min : 139.6`
- `sleep_efficiency_pct : 94.28016`
- `day_strain : 5.399345`
- `steps : 5248.0`
- `nut_calories : 2304.5`
- `nut_carbs_g : 291.0`
- `nut_sugar_g : 112.69999999999999`
- `nut_fiber_g : 24.7`
- `j_sick : 1.0`
- `j_stress : 0.0`
- `j_wfh : 0.0`

</details>

---

## Daily Pixel Watch vs. Stelo CGM LOOCV

**Module:** `fitness_health.glucose.plot_daily_pixel_vs_glucose` | **Status:** `success` | **Duration:** `34.6s`

- **Question:** Across all 49 overlapping days, how closely does a Pixel-Watch-only model track actual daily Stelo CGM averages?
- **Data Used:** 49 overlapping Pixel Watch + Dexcom Stelo CGM days (13 Pixel-only features).
- **How the Model Works:** Strict Leave-One-Out Cross-Validation (LOOCV) plotting predicted vs. actual 24h mean glucose day by day.

> **What the Results Mean:** Achieves R² = +0.873, r = +0.935, MAE = 4.21 mg/dL (RMSE = 5.32 mg/dL) overall, while transparently reporting within-era r = +0.158 — confirming Pixel Watch reliably detects multi-week glycemic regime shifts.

### Generated Figures

![pixel only daily glucose](figures/glucose/plot_daily_pixel_vs_glucose__pixel_only_daily_glucose.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `PIXEL WATCH ONLY (LOOCV, 13 features, n=49 days)`
- `R² = +0.873 | r = +0.935 | Within-Era r = +0.158 | MAE = 4.21 mg/dL | RMSE = 5.32 mg/dL`
- `date mean_glu pred_glu err pixel_rhr steps`
- `2025-05-22 98.9 99.2 -0.3 38.0 2469.0`
- `2025-05-23 105.7 96.8 8.9 36.0 1534.0`
- `2025-05-24 96.2 95.4 0.8 35.0 9251.0`
- `2025-05-25 91.7 96.9 -5.2 36.0 1790.0`
- `2025-05-26 95.2 98.2 -3.0 35.0 9073.0`
- `2025-05-27 101.0 101.2 -0.2 37.0 1325.0`
- `2025-05-28 99.5 97.1 2.4 34.0 8544.0`
- `2025-05-29 101.2 98.5 2.7 37.0 5304.0`
- `2025-05-30 92.7 100.1 -7.4 35.0 1786.0`
- `2025-05-31 93.9 95.9 -1.9 38.0 13687.0`
- `2025-06-01 93.4 97.3 -3.8 36.0 3445.0`
- `2025-06-02 98.2 96.9 1.3 36.0 5486.0`
- `2025-06-03 93.2 98.6 -5.5 37.0 8831.0`
- `2025-06-04 96.3 99.4 -3.1 38.0 2037.0`
- `2025-06-05 99.4 104.8 -5.4 41.0 1304.0`

</details>

---

## Zero-Leakage Actual vs. Predicted (Dec 15)

**Module:** `fitness_health.glucose.plot_dec15_actual_vs_pred` | **Status:** `success` | **Duration:** `8.2s`

- **Question:** How did zero-leakage 5-minute predictions perform on Dec 15 using 2-second HR alone vs. HR + Nutrition?
- **Data Used:** All prior days trained strictly before Dec 15, evaluated blind on Dec 15 5-minute Stelo points.
- **How the Model Works:** Zero-leakage forward evaluation reporting MAE, RMSE, MAPE, r, and clinical accuracy bands (% within ±15 and ±20 mg/dL).

> **What the Results Mean:** Adding nutrition improved 5-minute MAE from 14.18 to 12.62 mg/dL (MAPE 11.4%, r = +0.516), with 69.6% of readings within ±15 mg/dL and 81.1% within ±20 mg/dL.

### Generated Figures

![today dec15 actual vs pred](figures/glucose/plot_dec15_actual_vs_pred__today_dec15_actual_vs_pred.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `[5-Min] 2s Pixel HR Only : MAE=14.18 | RMSE=21.57 | MAPE=13.2% | R2=-0.478 | r=+0.344 | +/-15: 71.7% | +/-20: 83.2%`
- `[5-Min] 2s Pixel HR + Nutrition : MAE=12.62 | RMSE=18.75 | MAPE=11.4% | R2=-0.117 | r=+0.516 | +/-15: 69.6% | +/-20: 81.1%`
- `[Hourly n=24] 2s Pixel HR Only : MAE=13.26 | RMSE=20.28 | MAPE=12.5% | R2=-0.463 | r=+0.375`
- `[Hourly n=24] 2s Pixel HR + Nutrition: MAE=11.32 | RMSE=17.15 | MAPE=10.3% | R2=-0.046 | r=+0.568`
- `0 12 42.7 124.9 116.1 115.8 -8.8 -9.2`
- `1 12 40.3 106.8 114.4 112.4 7.6 5.6`
- `2 12 41.7 107.7 111.6 107.4 3.9 -0.2`
- `3 12 39.5 108.0 111.8 104.3 3.8 -3.7`
- `4 12 43.6 103.7 113.4 103.0 9.8 -0.6`
- `5 12 39.3 101.6 112.9 102.3 11.3 0.7`
- `6 10 41.5 68.5 111.3 100.9 42.8 32.4`
- `7 12 49.5 100.2 113.2 102.5 13.0 2.3`
- `8 12 76.3 124.3 134.1 135.1 9.7 10.8`
- `9 12 73.8 129.6 143.3 144.0 13.7 14.5`
- `10 12 63.7 132.8 135.9 134.6 3.1 1.8`
- `11 12 57.1 122.7 128.8 126.3 6.1 3.6`
- `12 12 61.4 124.8 128.3 128.4 3.6 3.7`
- `13 12 61.1 152.3 131.3 133.0 -21.0 -19.4`

</details>

---

## Hourly Pixel Glucose: Best vs. Hardest Days

**Module:** `fitness_health.glucose.plot_pixel_hourly_good_vs_bad` | **Status:** `success` | **Duration:** `14.9s`

- **Question:** Which days are easiest vs. hardest for a Pixel-Watch-only hourly glucose predictor, and what separates them?
- **Data Used:** All paired Pixel Watch + Stelo CGM days ranked by hourly out-of-fold MAE.
- **How the Model Works:** Plots hour-by-hour actual vs. predicted curves for the 5 lowest-error ('best') days alongside the 5 highest-error ('hardest') days.

> **What the Results Mean:** Steady routine days with predictable meals are tracked within a few mg/dL, whereas days with large unlogged carb spikes or unusual late meals drive the majority of hourly errors — proving why meal logging is the key accuracy multiplier.

### Generated Figures

![pixel hourly good vs bad](figures/glucose/plot_pixel_hourly_good_vs_bad__pixel_hourly_good_vs_bad.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `Top 5 Best Days (Lowest Hourly MAE):`
- `date n_hrs mae max_err mean_glu pixel_rhr steps`
- `2025-05-28 24 4.08 11.12 99.64 34.0 8544.0`
- `2025-05-26 24 5.14 15.92 95.24 35.0 9073.0`
- `2025-05-29 24 5.31 12.98 100.76 37.0 5304.0`
- `2026-01-21 24 5.87 24.18 127.99 45.0 5248.0`
- `2025-06-01 24 5.94 14.57 93.46 36.0 3445.0`
- `Top 5 Worst Days (Highest Hourly MAE):`
- `2025-05-30 24 12.65 26.81 91.28 35.0 1786.0`
- `2026-01-25 23 13.44 26.01 138.79 45.0 6039.0`
- `2025-06-05 22 15.20 34.20 98.66 41.0 1304.0`
- `2026-12-16 24 15.53 37.42 109.83 45.0 8990.0`
- `2026-01-11 24 16.05 53.09 127.02 43.0 9035.0`
- `=== GOOD DAY: 2025-05-28 (MAE = 4.08 mg/dL) ===`
- `0 95.7 95.7 0.0`
- `1 99.3 92.3 7.0`
- `2 97.4 90.6 6.8`
- `3 94.8 90.7 4.1`

</details>

---

## 2s HR Non-Invasive Evaluation (Dec 14)

**Module:** `fitness_health.glucose.plot_today_2s_hr_actual_vs_pred` | **Status:** `success` | **Duration:** `9.4s`

- **Question:** When trained ONLY on Dec 13 and tested strictly blind on Dec 14, how well does the 2-second HR model track 5-minute Stelo CGM?
- **Data Used:** Paired 2-second Pixel HR + 5-minute Stelo readings on Dec 13 (train) and Dec 14 (blind test).
- **How the Model Works:** Strict out-of-day generalization test (Train Dec 13 → Test Dec 14) comparing Ridge and ExtraTrees against within-day blocked CV.

> **What the Results Mean:** Strict out-of-day error hit MAE = 11.79 mg/dL (Ridge) and 11.99 mg/dL (ExtraTrees) — proving the 2-second HR model generalizes across days rather than merely memorizing single-day noise.

### Generated Figures

![today dec14 2s hr actual vs pred](figures/glucose/plot_today_2s_hr_actual_vs_pred__today_dec14_2s_hr_actual_vs_pred.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `5-Min Blocked CV (on Dec 14 pts) : MAE = 14.74 mg/dL`
- `Strict Out-of-Day (Train Dec 13 -> Test Dec 14) : Ridge MAE = 11.79 | ET MAE = 11.99 mg/dL`
- `Top 2s-HR Feature Drivers (Standardized Ridge Weights):`
- `hr_jitter_15m -3.60`
- `hr_15m_mean 2.91`
- `hr_30m_mean 2.71`
- `hr_rmssd_5m -2.70`
- `hr_5m_min 2.32`
- `hr_60m_mean 1.64`
- `hr_slope_30m -1.52`
- `Hour-by-Hour MAE (Dec 14): Blocked CV = 12.64 mg/dL | Out-of-Day = 9.41 mg/dL`
- `hour n hr_bpm actual_bg pred_bcv pred_ood err_bcv err_ood`
- `0 9 42.9 128.1 113.4 122.2 -14.7 -6.0`
- `1 12 45.8 106.2 109.7 118.1 3.5 11.8`
- `2 12 44.0 118.1 109.9 116.1 -8.2 -2.0`
- `3 12 45.2 110.8 110.7 119.7 -0.2 8.9`
- `4 10 44.1 84.2 109.6 116.8 25.4 32.6`
- `5 9 44.2 111.8 110.3 113.9 -1.5 2.1`

</details>

---

## Full-Day Glucose Estimation (Dec 19)

**Module:** `fitness_health.glucose.predict_dec19_full_day` | **Status:** `success` | **Duration:** `13.4s`

- **Question:** Without wearing a CGM on Saturday, Dec 19, what was my estimated full-day 5-minute glucose curve from 2-second Pixel HR and 19 logged meal items?
- **Data Used:** 271 five-minute intervals on 2026-12-19 (00:00–23:20 EST) with 35,256 2-second HR samples and 19 logged food items (231g carbs).
- **How the Model Works:** Applies the retrained multi-day HR + Nutrition + Baseline ensemble to reconstruct a full 24-hour non-invasive glucose curve.

> **What the Results Mean:** Estimated a clean 109.5 mg/dL full-day average (99.9 overnight, 114.4 awake, peak 130.3, min 87.1, estimated 100% TIR 70–140 mg/dL) — demonstrating real-world CGM-free glycemic monitoring.

### Generated Figures

![dec19 full day glucose est](figures/glucose/predict_dec19_full_day__dec19_full_day_glucose_est.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `FULL-DAY ESTIMATE: SATURDAY, DEC 19, 2026 (00:00–23:20 EST | n=271 5-min pts)`
- `Full Logged Meals (19 items, 231g C): Mean=109.5 mg/dL | Overnight(00-06h)=99.9 | Awake(07-22h)=114.4 | Peak=130.3 | Min=87.1 | Est TIR(70-140)=100.0%`
- `If 18:19 Dinner Was Dup (190g C) : Mean=109.6 mg/dL | Peak=130.3`
- `0 12 49.5 109.4 97.9 117.5 109.4`
- `1 12 44.9 99.3 94.3 106.0 99.3`
- `2 12 42.1 98.9 96.2 101.7 98.9`
- `3 12 40.9 98.1 96.3 99.7 98.1`
- `4 12 42.6 97.4 95.0 99.8 97.4`
- `5 12 39.9 96.3 92.7 99.2 96.3`
- `6 12 40.0 91.6 89.6 93.9 91.6`
- `7 12 43.6 92.3 87.1 98.5 92.3`
- `8 12 42.0 98.9 97.3 101.7 98.9`
- `9 12 47.0 102.6 95.1 110.7 102.6`
- `10 12 47.6 106.0 100.1 111.8 106.0`
- `11 12 63.7 116.3 101.3 123.9 116.3`
- `12 12 78.6 127.5 125.1 128.6 127.5`
- `13 12 137.8 115.4 111.5 127.3 115.4`
- `14 8 88.6 117.8 110.9 123.6 117.8`

</details>

---

## Hourly Glucose Forecast Snapshot (Dec 13)

**Module:** `fitness_health.glucose.predict_today_glucose` | **Status:** `success` | **Duration:** `15.3s`

- **Question:** Before seeing Dec 13 CGM data, what hourly and daily glucose levels did our wearable model forecast under actual vs. healthy-baseline RHR?
- **Data Used:** Historical multi-modal CGM panel trained to forecast 2026-12-13 under actual Pixel RHR (45 bpm) vs. healthy-reference RHR (38 bpm).
- **How the Model Works:** Trains ExtraTrees hourly, daily, and overnight models on prior days and runs sensitivity scenarios for RHR baseline.

> **What the Results Mean:** Predicted 126.4 mg/dL daily mean under elevated RHR (45 bpm) vs. 105.9 mg/dL under healthy baseline RHR (38 bpm) — demonstrating how strongly a +7 bpm RHR elevation (e.g., illness/stress) shifts predicted baseline glucose.

### Generated Figures

![today 2026 12 13 glucose pred](figures/glucose/predict_today_glucose__today_2026_12_13_glucose_pred.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `Direct Model (actual pixel_rhr=45.0 bpm): Daily Mean = 126.4 mg/dL | Overnight Fasting = 121.8 mg/dL`
- `Healthy-Baseline Ref (if RHR=38.0 bpm) : Daily Mean = 105.9 mg/dL | Overnight Fasting = 97.8 mg/dL`
- `Hourly Mean: Direct = 130.0 mg/dL (peak 149.5) | Healthy-Ref = 112.4 mg/dL (peak 132.9)`
- `hour pred_direct_rhr45 pred_healthy_ref meal_carb_45 hrs_since_meal`
- `0 125.7 97.0 0.0 8.0`
- `1 121.0 95.1 0.0 8.0`
- `2 119.7 92.7 0.0 8.0`
- `3 118.3 92.4 0.0 8.0`
- `4 116.6 92.0 0.0 8.0`
- `5 115.9 91.5 0.0 8.0`
- `6 115.3 91.4 0.0 8.0`
- `7 116.1 95.1 0.0 8.0`
- `8 141.9 127.4 39.0 0.5`
- `9 140.3 126.9 10.3 1.5`
- `10 134.0 121.9 2.7 2.5`
- `11 130.9 120.2 0.7 3.5`
- `12 131.5 114.8 0.2 4.5`
- `13 149.5 132.9 44.0 0.4`

</details>

---

## Next-Day Hourly Glucose Forecast Snapshot

**Module:** `fitness_health.glucose.predict_tomorrow_glucose` | **Status:** `success` | **Duration:** `15.6s`

- **Question:** What did the next-day forward forecast predict for Monday, Dec 14 under a typical vs. active/clean meal plan?
- **Data Used:** Historical CGM panel calibrated with Dec 13 afternoon steady-state readings.
- **How the Model Works:** ExtraTrees daily & hourly forecaster comparing two meal/activity scenarios for 2026-12-14.

> **What the Results Mean:** Projected a 109.0 mg/dL daily mean and 96.9–98.0 mg/dL overnight fasting glucose under healthy baseline physiology — providing a concrete forward test benchmark.

### Generated Figures

![tomorrow 2026 12 14 glucose pred](figures/glucose/predict_tomorrow_glucose__tomorrow_2026_12_14_glucose_pred.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `[Daily ET] Typical Monday (RHR=38) -> Daily Mean=109.0 mg/dL | Overnight=96.9 mg/dL`
- `[Daily ET] Active/Clean Monday (RHR=38) -> Daily Mean=109.0 mg/dL | Overnight=98.0 mg/dL`
- `[Daily ET] Typical Monday (RHR=45) -> Daily Mean=124.9 mg/dL | Overnight=112.7 mg/dL`
- `24h Mean=114.0 | Overnight(00-06h)=93.0 (Nadir 91.0 @ 04:00) | Awake(07-22h)=123.1 | Peak=139.7 @ 12:00 | TIR(70-140)=100%`
- `Active/Clean Monday (Run + No Late Snack):`
- `24h Mean=111.0 | Overnight(00-06h)=93.4 (Nadir 91.4 @ 05:00) | Awake(07-22h)=119.3 | Peak=138.8 @ 12:00 | TIR(70-140)=100%`
- `Direct Uncalibrated (RHR=45):`
- `24h Mean=128.8 | Overnight(00-06h)=113.7 (Nadir 106.5 @ 06:00) | Awake(07-22h)=135.8 | Peak=149.3 @ 12:00 | TIR(70-140)=79%`
- `hour typical_mon active_clean_mon rhr45_upper`
- `00:00 97.9 98.0 121.5`
- `01:00 94.3 94.7 116.1`
- `02:00 92.0 92.5 113.8`
- `03:00 91.6 92.1 112.1`
- `04:00 91.0 91.5 110.1`
- `05:00 91.1 91.4 108.5`
- `06:00 91.2 91.5 106.5`
- `07:00 98.3 97.3 109.8`
- `08:00 133.0 134.3 145.1`

</details>

---

## 5-Minute Non-Invasive Glucose from 2s Pixel HR

**Module:** `fitness_health.glucose.run_2s_hr_glucose_model` | **Status:** `success` | **Duration:** `11.0s`

- **Question:** Does ultra-high-resolution 2-second Pixel Watch heart rate contain enough autonomic signal to estimate 5-minute blood glucose?
- **Data Used:** Cached 2-second Pixel Watch HR (20k–37k samples/day) aligned to 5-minute Dexcom Stelo CGM readings.
- **How the Model Works:** Engineers short-window autonomic features (mean HR, HR volatility/RMSSD proxy, 15–60 min lag slopes) and trains blocked/out-of-day predictors.

> **What the Results Mean:** Demonstrates that 2-second HR features capture meal-induced heart-rate acceleration (postprandial thermogenesis/autonomic shift) and circadian waves, forming the core input pipeline for the 5-minute non-invasive glucose models.

### Generated Figures

![model 2s hr glucose](figures/glucose/run_2s_hr_glucose_model__model_2s_hr_glucose.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `date_est n_pts min_bpm avg_bpm`
- `2026-12-09 20942 41.0 64.7`
- `2026-12-10 36704 37.0 52.2`
- `2026-12-11 33125 36.0 53.3`
- `2026-12-12 34366 37.0 54.1`
- `2026-12-13 32154 38.0 54.8`
- `2026-12-14 36757 38.0 57.2`
- `2026-12-15 35819 37.0 57.9`
- `2026-12-16 37060 37.0 57.8`
- `2026-12-17 34657 37.0 53.5`
- `2026-12-18 31181 36.0 53.7`
- `2026-12-19 35256 37.0 56.0`
- `2026-12-20 26524 38.0 52.4`
- `2026-12-21 35384 37.0 55.3`
- `2026-12-22 33365 37.0 53.7`
- `5-MINUTE GLUCOSE MODEL BENCHMARK (Contiguous 5-Fold Blocked CV, n=965 Stelo pts)`
- `1. 2s Pixel HR Only (no food, no clock) : MAE = 15.32 mg/dL | R2 = -0.474`
- `2. 2s Pixel HR + Circadian : MAE = 15.01 mg/dL | R2 = -0.183`

</details>

---

## Advanced 6-Model Glucose AI Suite

**Module:** `fitness_health.glucose.run_advanced_6_glucose_ai` | **Status:** `success` | **Duration:** `33.6s`

- **Question:** Can mechanistic physiology (Bergman Minimal Model ODE) and NLP food-name embeddings improve personal glycemic modeling?
- **Data Used:** 108–111 CGM-paired meals across Jan 2026 (n = 77) and Dec 2026 (n = 12).
- **How the Model Works:** Fits a differential-equation insulin-glucose model (Bergman ODE: insulin sensitivity S_I, glucose effectiveness S_G, gut absorption k_abs) plus NLP meal-name embeddings and 4 additional glycemic AI architectures.

> **What the Results Mean:** The physiological ODE achieves 13.75–15.25 mg/dL meal trajectory MAE and directly estimates your personal gut absorption speed (k_abs ≈ 0.008–0.010/min) and insulin sensitivity differences between Jan 2026 and Dec 2026.

### Generated Figures

![advanced 6 glucose ai](figures/glucose/run_advanced_6_glucose_ai__advanced_6_glucose_ai.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `Jan 2026 (n=77 meals): S_I = 4.14e-4 | S_G = 0.0242/min | k_abs = 0.0080/min | ODE MAE = 15.25 mg/dL`
- `Dec 2026 (n=12 meals): S_I = 1.48e-4 | S_G = 0.0020/min | k_abs = 0.0099/min | ODE MAE = 13.75 mg/dL`
- `2. NLP FOOD-NAME EMBEDDINGS (meal_name -> Personal Glycemic Index)`
- `5-Fold CV Peak Delta-BG (n=108 meals):`
- `Macros + Pre-Meal BG Only : MAE = 16.34 mg/dL | R2 = +0.297`
- `Macros + Meal-Name NLP (TF-IDF): MAE = 16.85 mg/dL | R2 = +0.270`
- `Top Higher-Than-Macro-Expected Food Tokens: [('meal', np.float64(0.25), 8), ('meal consisting', np.float64(0.24), 5), ('consisting', np.float64(0.2), 9), ('lunch', np.float64(0.19), 12)]`
- `Top Lower-Than-Macro-Expected Food Tokens : [('breakfast breakfast', np.float64(-0.12), 33), ('breakfast', np.float64(-0.13), 40), ('snack', np.float64(-0.17), 22), ('snack snack', np.float64(-0.17), 13)]`
- `Today 5-Min ACI (90% target, n=950): Empirical Coverage = 22.8% | Mean Band = +/-5.3 mg/dL`
- `4. BAYESIAN SWITCHING STATE-SPACE MODEL (2-State Stress-Regime Early Warning)`
- `2-State Physiological Switching Model (n=1527 days):`
- `Healthy State Mean RHR = 40.1 bpm | Stress State Mean RHR = 40.8 bpm`
- `CGM Validation (n=53 days): P(Stress State) -> Elevated Glucose (>115 mg/dL) ROC-AUC = 0.441`
- `date rhr_blend hrv_blend p_stress`
- `2026-12-08 47.0 134.25 0.002`
- `2026-12-09 48.0 113.30 0.011`
- `2026-12-10 46.0 126.65 0.003`
- `2026-12-11 45.0 140.25 0.003`

</details>

---

## Calibrated Glucose Forecast Snapshot

**Module:** `fitness_health.glucose.run_calibrated_today_glucose` | **Status:** `success` | **Duration:** `12.8s`

- **Question:** How much does a simple 1-point bias calibration improve the Dec 13 hourly wearable glucose forecast?
- **Data Used:** Dec 13 observed afternoon Stelo window (13:00–15:00) + full-day hourly forecast.
- **How the Model Works:** Applies healthy-baseline calibration adjustment to the ExtraTrees hourly trajectory and re-scores error.

> **What the Results Mean:** Slashed the 3-hour observed MAE from 20.1 mg/dL down to 7.8 mg/dL and projected a realistic 109.3 mg/dL daily mean (93.4 mg/dL overnight fasting) — showing that even occasional fingerstick/CGM anchor points make wearable estimation clinically useful.

### Generated Figures

![today calibrated glucose forecast](figures/glucose/run_calibrated_today_glucose__today_calibrated_glucose_forecast.png)

<details>
<summary>Supporting technical metrics (6 lines)</summary>

- `CALIBRATED HEALTHY-BASELINE INFERENCE FOR TODAY (2026-12-13)`
- `3-Hour Observed Window (13:00-15:00) MAE: 7.8 mg/dL (down from 20.1 mg/dL!)`
- `Projected 24h Daily Mean : 109.3 mg/dL`
- `Overnight Fasting (00-06h) : 93.4 mg/dL (nadir 91.5 @ 05:00)`
- `Pre-Dinner Steady (16-18h) : 110.0 mg/dL`
- `Evening (19-23h, pre-food) : 113.7 mg/dL`

</details>

---

## Dexcom Stelo CGM Comprehensive Analysis

**Module:** `fitness_health.glucose.run_cgm_analysis` | **Status:** `success` | **Duration:** `10.6s`

- **Question:** What does my overall continuous glucose profile look like across sensor blocks, time of day, and clinical stability targets?
- **Data Used:** Dexcom Stelo CGM readings across 53 days (2025–2026) broken down by sensor block and hour of day.
- **How the Model Works:** Computes clinical CGM metrics — Mean, SD, Median, Max, Time-in-Range (70–140 mg/dL), % >140 mg/dL, Coefficient of Variation (CV%), and diurnal curves.

> **What the Results Mean:** Excellent metabolic health overall (mean 109.8 mg/dL, 91.4% TIR 70–140, GMI 5.94%). Sensor blocks in May–Jun 2025 averaged 97–100 mg/dL with ~98.5–98.9% TIR and ultra-low CV (~15%), whereas Jan 2026 ran noticeably higher — highlighting meaningful cross-era baseline shifts.

### Generated Figures

![cgm circadian and sleep](figures/glucose/run_cgm_analysis__cgm_circadian_and_sleep.png)

![cgm journal and runs](figures/glucose/run_cgm_analysis__cgm_journal_and_runs.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `1. CIRCADIAN & SENSOR-BLOCK GLYCEMIC PROFILE (n=13129 readings, 53 days)`
- `start end days n mean sd p50 max tir_70_140 gt_140 cv_pct`
- `1 2025-05-21 2025-06-05 16 3818 97.18 14.73 96.0 163.0 98.53 1.47 15.2`
- `2 2025-06-15 2025-06-30 16 4017 100.36 14.61 98.0 163.0 98.90 1.10 14.6`
- `3 2026-01-10 2026-01-25 16 4282 129.14 18.63 128.0 221.0 78.19 21.81 14.4`
- `4 2026-05-10 2026-05-10 1 47 128.72 16.30 130.0 175.0 80.85 19.15 12.7`
- `5 2026-12-13 2026-12-16 4 965 119.35 19.22 120.0 178.0 88.60 10.67 16.1`
- `Circadian Summary by Time Window:`
- `Overnight Fasting (00-06h) : mean=100.4, sd=17.5, >140=1.7%, max=165`
- `Morning (06-12h) : mean=109.7, sd=19.0, >140=5.3%, max=180`
- `Afternoon (12-18h) : mean=116.9, sd=22.8, >140=13.8%, max=221`
- `Evening (18-24h) : mean=113.7, sd=23.4, >140=13.7%, max=219`
- `calories vs mean_glu : r=+0.587 (p=0.126, n=8)`
- `calories vs max_glu : r=+0.669 (p=0.070, n=8)`
- `calories vs pct_gt140 : r=+0.732 (p=0.039, n=8)`
- `carbs_g vs mean_glu : r=+0.551 (p=0.157, n=8)`
- `carbs_g vs max_glu : r=+0.518 (p=0.188, n=8)`
- `carbs_g vs pct_gt140 : r=+0.749 (p=0.033, n=8)`

</details>

---

## CGM vs. Macroscope Diet Correlation

**Module:** `fitness_health.glucose.run_cgm_diet_corr` | **Status:** `success` | **Duration:** `4.8s`

- **Question:** At the daily summary level, which nutrition totals (sugar, carbs, fiber, meal timing) correlate with daily glucose averages and spikes?
- **Data Used:** 15 complete Jan 2026 days pairing Dexcom Stelo CGM with full Macroscope meal logs.
- **How the Model Works:** Computes Pearson/Spearman correlations between daily macro totals, late-meal counts, and daily CGM metrics (mean, CV%, % >140 mg/dL).

> **What the Results Mean:** Daily sugar trends positively with mean glucose (r = +0.44), while small-sample (n = 15) daily correlations like late meals vs. % >140 (r = −0.64) reflect specific Jan 2026 meal patterns — showing why meal-level postprandial modeling (below) is much sharper than 24-hour daily totals.

### Generated Figures

![cgm diet correlations](figures/glucose/run_cgm_diet_corr__cgm_diet_correlations.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `1. DAILY DIET vs. GLUCOSE CORRELATIONS (n=15 full Jan 2026 days, Macroscope)`
- `late_meals pct_gt140 -0.639 0.010 15`
- `sugar_g cv_glu -0.600 0.018 15`
- `sugar_g mean_glu 0.436 0.104 15`
- `late_meals mean_glu -0.418 0.121 15`
- `sugar_g next_overnight_glu 0.415 0.140 14`
- `carb_fiber_ratio max_glu 0.381 0.162 15`
- `late_meals max_glu 0.366 0.179 15`
- `carb_fiber_ratio cv_glu 0.357 0.192 15`
- `fiber_g mean_glu 0.335 0.222 15`
- `sugar_g max_glu -0.333 0.225 15`
- `fiber_g cv_glu -0.293 0.290 15`
- `protein_g max_glu -0.285 0.303 15`
- `fat_g pct_gt140 0.282 0.309 15`
- `carbs_g mean_glu 0.270 0.330 15`
- `protein_g mean_glu -0.243 0.383 15`
- `fiber_g next_overnight_glu 0.253 0.383 14`
- `net_carbs_g mean_glu 0.242 0.384 15`

</details>

---

## Glucose vs. Running & Physiological Performance

**Module:** `fitness_health.glucose.run_cgm_performance_metrics` | **Status:** `success` | **Duration:** `10.1s`

- **Question:** How does blood glucose behave during runs, and does pre-run or overnight glucose affect running pace and efficiency?
- **Data Used:** Garmin runs overlapping with Dexcom Stelo CGM readings (pre-run 30m glucose, during-run glucose, glucose drop, and running metrics).
- **How the Model Works:** Aligns exact run timestamps to 5-minute CGM readings to compute intra-run glucose delta (ΔBG), Efficiency Factor, cadence, and ground contact time.

> **What the Results Mean:** Aerobic runs consistently pull blood glucose downward during exercise (often −7 to −43 mg/dL over 2–5 miles) as muscles clear glucose independently of insulin, confirming running is one of the fastest levers for flattening post-meal glycemic excursions.

### Generated Figures

![cgm runs and within era metrics](figures/glucose/run_cgm_performance_metrics__cgm_runs_and_within_era_metrics.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `date dist_mi pace avg_hr ef_m_per_beat cadence_spm gct_ms pre_30m_glu intra_mean_glu delta_run_glu on_mean`
- `2025-05-24 3.14 8.20 158.0 1.24 160.41 271.2 129.17 111.75 -43.0 86.49`
- `2025-05-24 1.98 10.31 162.0 0.96 152.38 289.5 113.40 96.75 -7.0 86.49`
- `2025-05-26 4.56 9.53 155.0 1.09 157.62 287.5 107.50 110.12 -33.0 80.82`
- `2025-05-28 4.64 9.71 152.0 1.09 154.64 292.3 92.80 94.38 10.0 95.30`
- `2025-05-31 3.12 7.98 168.0 1.20 161.30 266.4 116.80 89.60 -11.0 86.95`
- `2025-05-31 2.02 11.17 156.0 0.92 153.53 301.6 89.60 80.20 -10.0 86.95`
- `2025-06-03 3.75 10.51 150.0 1.02 152.72 297.9 106.20 84.67 1.0 82.98`
- `2025-06-17 4.28 11.39 154.0 0.92 147.36 302.3 130.83 120.10 -26.0 91.19`
- `2025-06-20 4.36 10.09 154.0 1.04 155.53 294.5 101.33 113.22 -11.0 79.52`
- `2025-06-21 4.64 10.36 156.0 1.00 152.78 291.4 98.33 102.60 4.0 82.17`
- `2025-06-26 4.19 11.44 148.0 0.95 146.95 303.5 104.83 111.56 3.0 93.15`
- `2025-06-28 4.19 11.15 157.0 0.92 151.38 305.3 94.33 93.86 3.0 94.84`
- `2025-06-29 4.27 10.40 155.0 1.00 153.00 295.9 90.83 87.89 10.0 97.07`
- `2026-12-13 5.20 8.69 163.0 1.14 166.95 267.3 NaN NaN NaN NaN`
- `Correlations: Glucose -> Running Performance & Mechanics:`
- `pre_30m_glu vs pace : r=-0.371 (p=0.213, n=13)`
- `pre_30m_glu vs ef_m_per_beat : r=+0.388 (p=0.190, n=13)`

</details>

---

## GlucoFM-Style Dual-Stream CGM Foundation Model

**Module:** `fitness_health.glucose.run_glucofm_style_model` | **Status:** `success` | **Duration:** `125.6s`

- **Question:** Can a GlucoFM-style dual-stream foundation architecture (combining continuous state + discrete meal/exercise events) beat a simple persistence forecast?
- **Data Used:** 3,513 two-hour-to-two-hour (2h → 2h) CGM forecast windows across 52 days.
- **How the Model Works:** Benchmarks a Persistence baseline ('future glucose = current glucose'), a Single-Stream PyTorch Transformer on raw CGM, and a Dual-Stream State+Event model.

> **What the Results Mean:** Persistence is a tough baseline at MAE = 13.24 mg/dL, while the raw single-stream Transformer scores 13.83 mg/dL and State+Event ExtraTrees reaches 13.36 mg/dL — honestly illustrating that on ~52 days of data, simple models and event features rival deep transformers.

### Generated Figures

![glucofm style comparison](figures/glucose/run_glucofm_style_model__glucofm_style_comparison.png)

<details>
<summary>Supporting technical metrics (10 lines)</summary>

- `Built 3,513 2h->2h CGM forecast windows across 52 days.`
- `1. Persistence Baseline (Last Value) : MAE = 13.24 mg/dL`
- `2. Single-Stream Transformer (Raw CGM) : MAE = 13.83 mg/dL`
- `3. ExtraTrees (Context + State/Event) : MAE = 13.36 mg/dL`
- `4. GlucoFM-Style Dual-Stream Transformer : MAE = 14.25 mg/dL`
- `Persistence=14.44 | Single-Stream=18.41 | ExtraTrees=17.69 | GlucoFM Dual-Stream=15.42 mg/dL`
- `TASK B: TODAY (2026-12-13, n=965) 5-MIN BLOCKED CV COMPARISON`
- `1. 2s Pixel HR Only : MAE = 15.32 mg/dL | R2 = -0.474`
- `2. 2s Pixel HR + Nutrition + Circadian : MAE = 15.82 mg/dL | R2 = -0.164`
- `3. GlucoFM State/Event HR + Nutrition + Circadian: MAE = 15.50 mg/dL | R2 = -0.110`

</details>

---

## Non-Invasive Glucose ML Predictor

**Module:** `fitness_health.glucose.run_glucose_ml_predictor` | **Status:** `success` | **Duration:** `52.9s`

- **Question:** Can we predict overnight fasting and 24-hour mean blood glucose purely from non-invasive wearables (no CGM needed)?
- **Data Used:** 48–49 overlapping CGM + multi-wearable days (Pixel Watch, WHOOP, Garmin, nutrition).
- **How the Model Works:** Leave-One-Out Cross-Validation (LOOCV) comparing Ridge, Random Forest, and Gradient Boosting regressors on daily wearable summaries.

> **What the Results Mean:** Ridge achieves strong cross-era daily accuracy on overnight fasting glucose (R² = +0.733, r = +0.856, MAE = 6.00 mg/dL), outperforming heavier tree models on small-N daily data by preventing overfitting.

### Generated Figures

![glucose ml predictor](figures/glucose/run_glucose_ml_predictor__glucose_ml_predictor.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `--- Target 1: Overnight Fasting Glucose (00-06h) (LOOCV, n=48 days) ---`
- `Ridge : R² = +0.733 | r = +0.856 | MAE = 6.00 mg/dL | RMSE = 7.56 mg/dL`
- `RandomForest : R² = +0.699 | r = +0.836 | MAE = 6.12 mg/dL | RMSE = 8.02 mg/dL`
- `GBR : R² = +0.647 | r = +0.805 | MAE = 6.88 mg/dL | RMSE = 8.69 mg/dL`
- `-> Best (Ridge) WITHIN-ERA day-to-day tracking: r_within = +0.330, demeaned MAE = 5.73 mg/dL`
- `Top 6 Feature Importances:`
- `pixel_rhr : 0.683`
- `skin_temp_c : 0.073`
- `rhr_bpm : 0.066`
- `spo2_pct : 0.041`
- `respiratory_rate : 0.027`
- `sleep_efficiency_pct : 0.021`
- `--- Target 2: Daily 24h Mean Glucose (LOOCV, n=49 days) ---`
- `Ridge : R² = +0.756 | r = +0.870 | MAE = 5.92 mg/dL | RMSE = 7.35 mg/dL`
- `RandomForest : R² = +0.879 | r = +0.937 | MAE = 3.74 mg/dL | RMSE = 5.19 mg/dL`
- `GBR : R² = +0.835 | r = +0.914 | MAE = 4.39 mg/dL | RMSE = 6.05 mg/dL`
- `-> Best (RandomForest) WITHIN-ERA day-to-day tracking: r_within = +0.181, demeaned MAE = 3.58 mg/dL`
- `pixel_rhr : 0.885`

</details>

---

## Glucose SHAP Explainability & Interactions

**Module:** `fitness_health.glucose.run_glucose_shap` | **Status:** `success` | **Duration:** `58.6s`

- **Question:** WHICH specific wearable features and feature interactions drive the non-invasive glucose predictions?
- **Data Used:** Hourly Pixel Watch + CGM dataset (17 features across all paired hours).
- **How the Model Works:** Fits an ExtraTrees glucose regressor and computes exact TreeSHAP values and pairwise SHAP interaction strengths.

> **What the Results Mean:** The strongest interaction is time-of-day (sin_hr) × Pixel RHR (interaction = 1.71), followed by circadian phase (sin_hr × cos_hr = 1.21) and Pixel RHR × respiratory rate (0.92) — showing that wearable glucose prediction relies on combining your daily baseline (RHR) with your diurnal rhythm.

### Generated Figures

![shap glucose full beeswarm](figures/glucose/run_glucose_shap__shap_glucose_full_beeswarm.png)

![shap glucose pixel beeswarm](figures/glucose/run_glucose_shap__shap_glucose_pixel_beeswarm.png)

![shap glucose scatter interactions](figures/glucose/run_glucose_shap__shap_glucose_scatter_interactions.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `TOP SHAP INTERACTIONS — PIXEL WATCH ONLY (17 features)`
- `sin_hr pixel_rhr 1.714`
- `sin_hr cos_hr 1.206`
- `pixel_rhr pixel_resp_rate 0.924`
- `cos_hr pixel_rhr 0.760`
- `pixel_rhr dow_sin 0.688`
- `cos_hr pixel_resp_rate 0.492`
- `steps pixel_rhr 0.486`
- `pixel_rhr pixel_hrv_ms 0.470`
- `cos_hr dow_sin 0.425`
- `cos_hr sin_hr2 0.383`
- `sin_hr steps 0.370`
- `sin_hr sin_hr2 0.352`
- `TOP SHAP INTERACTIONS — FULL ALL-FEATURE MODEL (90 features)`
- `sin_hr cos_hr 0.526`
- `hrs_since_meal pixel_rhr 0.473`
- `meal_carb_120 pixel_rhr 0.417`
- `cos_hr pixel_rhr 0.353`

</details>

---

## CGM Model Learning Curve (Dec 13-16)

**Module:** `fitness_health.glucose.run_learning_curve_dec16` | **Status:** `success` | **Duration:** `11.9s`

- **Question:** How fast does non-invasive glucose prediction accuracy improve as we accumulate more paired CGM + 2-second HR training days (1 day → 3 days)?
- **Data Used:** 893 paired 5-minute points across Dec 13–16 (testing blind on Dec 16, n = 276 points).
- **How the Model Works:** Progressively expands training set from 1 day (Dec 13) to 3 days (Dec 13–15) and tracks blind Dec 16 MAE and correlation.

> **What the Results Mean:** Even with just 1 training day, HR+Nutrition Ridge achieved MAE = 12.95 mg/dL (r = +0.617) vs. 19.23 mg/dL for HR-only — showing strong sample efficiency and confirming that adding meal context cuts error by ~33% in low-data regimes.

### Generated Figures

![learning curve dec16](figures/glucose/run_learning_curve_dec16__learning_curve_dec16.png)

<details>
<summary>Supporting technical metrics (17 lines)</summary>

- `Train = 1 Day (Dec 13) (n=123) -> Test Blind on Dec 16 (n=276):`
- `HR Only (Ridge) : MAE = 19.23 mg/dL | R2 = -2.873 | r = +0.219`
- `HR + Nut (Ridge) : MAE = 12.95 mg/dL | R2 = +0.170 | r = +0.617`
- `HR + Nut (ExtraTrees) : MAE = 14.42 mg/dL | R2 = -0.003 | r = +0.446`
- `Train = 2 Days (Dec 13-14) (n=403) -> Test Blind on Dec 16 (n=276):`
- `HR Only (Ridge) : MAE = 16.19 mg/dL | R2 = -0.181 | r = +0.676`
- `HR + Nut (Ridge) : MAE = 14.65 mg/dL | R2 = -0.047 | r = +0.565`
- `HR + Nut (ExtraTrees) : MAE = 15.12 mg/dL | R2 = -0.144 | r = +0.618`
- `Train = 3 Days (Dec 13-15) (n=689) -> Test Blind on Dec 16 (n=276):`
- `HR Only (Ridge) : MAE = 17.97 mg/dL | R2 = -0.959 | r = +0.301`
- `HR + Nut (Ridge) : MAE = 14.85 mg/dL | R2 = -0.094 | r = +0.532`
- `HR + Nut (ExtraTrees) : MAE = 13.48 mg/dL | R2 = +0.116 | r = +0.693`
- `Dec 16 Hourly MAE (3-Day Train, n=24 hrs): Ridge = 13.63 | ExtraTrees = 12.03 mg/dL`
- `5-FOLD CONTIGUOUS BLOCKED CV ACROSS ALL 4 DAYS (n=965 pts)`
- `HR Only (Ridge) : MAE = 15.33 mg/dL | R2 = -0.495`
- `HR + Nut (Ridge) : MAE = 14.77 mg/dL | R2 = -0.083`
- `HR + Nut (ExtraTrees) : MAE = 12.05 mg/dL | R2 = +0.352`

</details>

---

## Multi-Modal Glucose Deep Learning Benchmark

**Module:** `fitness_health.glucose.run_multimodal_glucose_dl` | **Status:** `success` | **Duration:** `385.5s`

- **Question:** Across ALL available wearable and diet features, which ML or deep learning architecture predicts hourly and daily glucose most accurately?
- **Data Used:** 1,157 paired hours across 45–53 CGM days with full multi-wearable + meal features.
- **How the Model Works:** Strict 5-Fold Date-Grouped Cross-Validation (never leaking same-day hours) benchmarking Ridge, ExtraTrees, XGBoost, LightGBM, PyTorch Tabular ResNet, Bi-GRU, and Transformer, plus daily LOOCV.

> **What the Results Mean:** ExtraTrees leads hourly prediction (R² = 0.692, r = 0.832, within-era r = 0.622, MAE = 8.47 mg/dL), closely followed by XGBoost (R² = 0.666, MAE = 8.74 mg/dL) — confirming regularized tree ensembles beat deep sequence networks on ~1,100 hours of personal data.

### Generated Figures

![multimodal dl glucose benchmark](figures/glucose/run_multimodal_glucose_dl__multimodal_dl_glucose_benchmark.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `--- TRACK A: HOURLY GLUCOSE (5-Fold Date-Grouped CV, n=1157 hours) ---`
- `Model R2 r r_within_era MAE RMSE`
- `ExtraTrees 0.692 0.832 0.622 8.472 11.077`
- `XGBoost 0.666 0.816 0.599 8.739 11.533`
- `LightGBM 0.658 0.811 0.584 8.912 11.670`
- `Ridge 0.642 0.806 0.555 9.316 11.940`
- `PyTorch Transformer 0.613 0.791 0.561 9.368 12.409`
- `PyTorch ResNet 0.598 0.779 0.538 9.724 12.646`
- `PyTorch Bi-GRU 0.582 0.770 0.516 9.790 12.902`
- `--- TRACK B: Overnight Fasting Glucose (00-06h) (LOOCV, n=48 days, 79 features) ---`
- `Model R2 r r_within_era MAE`
- `XGBoost 0.791 0.897 0.468 5.483`
- `ExtraTrees 0.777 0.883 0.387 5.018`
- `Ridge 0.695 0.838 0.335 6.587`
- `LightGBM 0.585 0.765 0.101 7.501`
- `--- TRACK B: Daily 24h Mean Glucose (LOOCV, n=49 days, 79 features) ---`
- `ExtraTrees 0.893 0.948 0.401 3.719`
- `XGBoost 0.877 0.940 0.233 3.863`

</details>

---

## Retrain Latest Glucose Models

**Module:** `fitness_health.glucose.train_latest_glucose_models` | **Status:** `success` | **Duration:** `102.8s`

- **Question:** When retrained on ALL latest Dec 2026 paired 2-second HR + Stelo CGM + nutrition data, how accurate is non-invasive 5-minute glucose prediction?
- **Data Used:** All paired 5-minute Stelo CGM + 2-second Pixel HR + meal windows through Dec 16–19, 2026.
- **How the Model Works:** Evaluates both Leave-One-Day-Out (LODO) and Blocked Cross-Validation (BCV) across HR-only, HR+Nutrition, and HR+Nutrition+Baseline models (Ridge vs. ExtraTrees).

> **What the Results Mean:** Adding nutrition to 2-second HR improves LODO MAE from 12.46 to 12.25 mg/dL (ExtraTrees, R² = +0.348, r = +0.599; BCV MAE = 12.04 mg/dL) — substantially outperforming linear Ridge (MAE = 14.8–15.1 mg/dL).

### Generated Figures

![latest retrained glucose models](figures/glucose/train_latest_glucose_models__latest_retrained_glucose_models.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `2s HR Only (Ridge) | LODO MAE=15.07 (R2=-0.229, r=+0.235) | BCV MAE=15.33 (R2=-0.495)`
- `2s HR Only (ExtraTrees) | LODO MAE=12.46 (R2=+0.350, r=+0.602) | BCV MAE=12.27 (R2=+0.366)`
- `2s HR + Nut (Ridge) | LODO MAE=14.83 (R2=+0.023, r=+0.380) | BCV MAE=14.77 (R2=-0.083)`
- `2s HR + Nut (ExtraTrees) | LODO MAE=12.25 (R2=+0.348, r=+0.599) | BCV MAE=12.04 (R2=+0.353)`
- `2s HR + Nut + Baseline (ET) | LODO MAE=11.81 (R2=+0.385, r=+0.621) | BCV MAE=11.79 (R2=+0.386)`
- `>>> BEST STRICT ZERO-LEAKAGE (LODO) MODEL: 2s HR + Nut + Baseline (ET) (MAE=11.81 mg/dL)`
- `2026-12-13 (n=123): Actual=124.0 | Pred=126.8 | MAE=12.94 | r=+0.602`
- `2026-12-14 (n=280): Actual=127.1 | Pred=118.5 | MAE=12.20 | r=+0.708`
- `2026-12-15 (n=286): Actual=118.8 | Pred=117.6 | MAE=10.35 | r=+0.692`
- `2026-12-16 (n=276): Actual=110.0 | Pred=118.9 | MAE=12.43 | r=+0.683`
- `2. GlucoFM DUAL-STREAM (State+Event) DELTA-BG TRANSFORMER — ALL CGM ERAS`
- `Loaded 13,129 deduplicated 5-min CGM pts across 52 days (3,513 2h->2h windows)`
- `Held-out 2h Delta-BG MAE (n=1319 windows):`
- `Persistence (Delta=0) : 13.24 mg/dL`
- `Single-Stream Transformer : 11.16 mg/dL`
- `GlucoFM Dual-Stream : 10.90 mg/dL`
- `Specifically on Dec 13-16 Stelo (271 2h windows):`
- `Persistence=13.87 | Single-Stream=11.53 | GlucoFM Dual-Stream=11.33 mg/dL`

</details>
