# ❤️ Physiology, High-Res HR & Nutrition

> 463k+ 2-second Pixel Watch heart-rate analytics, post-run Heart Rate Recovery (HRR), and 5-way Macroscope & Google Health nutrition modeling.

- **Updated:** `2026-12-24 05:29 UTC`
- **Modules Succeeded:** `13/13`
- **Interactive HTML Version:** [`physiology_nutrition.html`](physiology_nutrition.html)
- **Plain-English Data & Methods Guide:** [`GUIDE.md`](GUIDE.md) · [`guide.html`](guide.html)
- **Companion Notebook:** [`01_data_overview_and_physiology.ipynb`](../notebooks/01_data_overview_and_physiology.ipynb)

## Module Execution Summary

| Module | Title | Status | Duration | Charts |
| :--- | :--- | :---: | :---: | :---: |
| `analyze_hr_dec9` | [High-Res HR Deep-Dive Snapshot (Dec 9)](#analyze-hr-dec9) | `success` | 4.4s | 1 |
| `analyze_hr_today` | [High-Res HR Deep-Dive Snapshot (Dec 7)](#analyze-hr-today) | `success` | 4.5s | 1 |
| `analyze_post_run_hrr` | [Post-Run Heart Rate Recovery (HRR)](#analyze-post-run-hrr) | `success` | 9.2s | 1 |
| `run_body_composition_performance` | [Body Composition vs. Running Performance & VO2 Max](#run-body-composition-performance) | `success` | 7.0s | 1 |
| `run_nutrition_5way` | [5-Way Nutrition Analytics Suite](#run-nutrition-5way) | `success` | 5.3s | 2 |
| `run_optimal_meal_playbook` | [Personal Optimal Meal Playbook & Recommender](#run-optimal-meal-playbook) | `success` | 11.2s | 1 |
| `run_overnight_spo2_biometrics` | [Overnight SpO2, Respiratory Rate & Skin-Temp Stability](#run-overnight-spo2-biometrics) | `success` | 4.8s | 1 |
| `run_pixel_2s_6models` | [Pixel Watch 2-Second HR 6-Model Suite](#run-pixel-2s-6models) | `success` | 36.2s | 2 |
| `run_race_time_predictor` | [Running Race-Time & Aerobic Threshold Predictor](#run-race-time-predictor) | `success` | 2.3s | 1 |
| `run_sensor_calibration_audit` | [3-Wearable Sensor Calibration & Agreement Audit](#run-sensor-calibration-audit) | `success` | 4.0s | 1 |
| `run_training_zone_distribution` | [HR & Power Training Zone Distribution (80/20 Audit)](#run-training-zone-distribution) | `success` | 5.1s | 1 |
| `run_treadmill_hills_biomechanics` | [Outdoor vs. Treadmill & Hill/Elevation Biomechanics](#run-treadmill-hills-biomechanics) | `success` | 4.6s | 1 |
| `run_workout_timing_optimizer` | [Circadian Workout Timing & Running Performance Optimizer](#run-workout-timing-optimizer) | `success` | 14.3s | 1 |

---

## High-Res HR Deep-Dive Snapshot (Dec 9)

**Module:** `fitness_health.physiology.analyze_hr_dec9` | **Status:** `success` | **Duration:** `4.4s`

- **Question:** Outside of workouts, when did my heart rate spike during the day on Dec 9, indicating non-exercise physiological stress?
- **Data Used:** 20,942 cached 2-second Pixel Watch HR samples from 2026-12-09 paired with logged cycling workout (17:46–18:31 EST).
- **How the Model Works:** Masks out workout windows (±5 min buffer), establishes an overnight sleep HR baseline, and detects the top 15-minute non-workout stress windows.

> **What the Results Mean:** After masking the 45-min evening ride, daytime non-workout stress peaked between 15:08–15:22 (mean 78 bpm, +27.8 bpm above sleep baseline) and 12:41–12:55 (76.9 bpm), showing how 2-second HR pinpoints workday sympathetic arousal.

### Generated Figures

![hr stress dec9](figures/physiology/analyze_hr_dec9__hr_stress_dec9.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `workouts_est [#1]: type=cycling, start_est=17:46, end_est=18:31`
- `peak_non_workout_1min: time=17:11, mean_bpm=96.1, max_raw_bpm=120`
- `top_5_non_workout_15min_stress_windows [#1]: start=15:08, end=15:22, mean_15m_bpm=78, peak_1m_bpm=87.1, peak_raw_bpm=92, above_sleep_base_bpm=27.8`
- `top_5_non_workout_15min_stress_windows [#2]: start=12:41, end=12:55, mean_15m_bpm=76.9, peak_1m_bpm=86.4, peak_raw_bpm=95, above_sleep_base_bpm=26.8`
- `top_5_non_workout_15min_stress_windows [#3]: start=19:32, end=19:46, mean_15m_bpm=75.6, peak_1m_bpm=84.1, peak_raw_bpm=92, above_sleep_base_bpm=25.5`
- `top_5_non_workout_15min_stress_windows [#4]: start=17:25, end=17:39, mean_15m_bpm=75.2, peak_1m_bpm=87, peak_raw_bpm=87, above_sleep_base_bpm=25.1`
- `top_5_non_workout_15min_stress_windows [#5]: start=12:02, end=12:16, mean_15m_bpm=73.9, peak_1m_bpm=81.7, peak_raw_bpm=88, above_sleep_base_bpm=23.8`
- `hourly_breakdown [#1]: hour_est=10:00, n_mins=39, mean_bpm=59.3, min_bpm=47, max_bpm=90, p90_bpm=71.3, has_workout=False`
- `hourly_breakdown [#2]: hour_est=11:00, n_mins=60, mean_bpm=59.9, min_bpm=46, max_bpm=92, p90_bpm=74.5, has_workout=False`
- `hourly_breakdown [#3]: hour_est=12:00, n_mins=60, mean_bpm=72.4, min_bpm=51, max_bpm=95, p90_bpm=83.4, has_workout=False`
- `hourly_breakdown [#4]: hour_est=13:00, n_mins=60, mean_bpm=63.9, min_bpm=52, max_bpm=85, p90_bpm=72.3, has_workout=False`
- `hourly_breakdown [#5]: hour_est=14:00, n_mins=60, mean_bpm=63.2, min_bpm=49, max_bpm=95, p90_bpm=75.6, has_workout=False`
- `hourly_breakdown [#6]: hour_est=15:00, n_mins=60, mean_bpm=73, min_bpm=48, max_bpm=96, p90_bpm=80.8, has_workout=False`
- `hourly_breakdown [#7]: hour_est=16:00, n_mins=60, mean_bpm=59.2, min_bpm=45, max_bpm=83, p90_bpm=67.3, has_workout=False`
- `hourly_breakdown [#8]: hour_est=17:00, n_mins=55, mean_bpm=84.8, min_bpm=45, max_bpm=146, p90_bpm=140, has_workout=True`
- `hourly_breakdown [#9]: hour_est=18:00, n_mins=37, mean_bpm=135, min_bpm=90, max_bpm=148, p90_bpm=143, has_workout=True`
- `hourly_breakdown [#10]: hour_est=19:00, n_mins=49, mean_bpm=66.3, min_bpm=48, max_bpm=102, p90_bpm=78.9, has_workout=False`
- `hourly_breakdown [#11]: hour_est=20:00, n_mins=60, mean_bpm=59.6, min_bpm=48, max_bpm=87, p90_bpm=70.5, has_workout=False`

</details>

---

## High-Res HR Deep-Dive Snapshot (Dec 7)

**Module:** `fitness_health.physiology.analyze_hr_today` | **Status:** `success` | **Duration:** `4.5s`

- **Question:** What did my latest full day's high-resolution 2-second heart-rate profile, workout load, and peak stress windows look like?
- **Data Used:** 33,365 cached 2-second Pixel Watch HR samples from the most recent complete cached day (2026-12-22) + Garmin/WHOOP workout logs.
- **How the Model Works:** Aggregates 2-second samples to 1-minute and hourly percentiles (p10/mean/p90) and identifies peak 1-min, 5-min, and 15-min windows above sleep RHR.

> **What the Results Mean:** Captures the full 45-minute run cleanly (peak 1-min HR 170 bpm, max 172 bpm, avg 156–161 bpm) alongside quiet daytime recovery bands, giving a granular autonomic view of exercise vs. resting tone.

### Generated Figures

![hr stress dec7](figures/physiology/analyze_hr_today__hr_stress_dec7.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `workouts_logged_today [#1]: source=whoop, activity_type=running, duration_min=45.8, avg_hr=156, max_hr=172`
- `workouts_logged_today [#2]: source=garmin, activity_type=running, duration_min=43.2, avg_hr=161, max_hr=172`
- `peak_1min: time=17:00, mean_bpm=170, max_raw_bpm=172`
- `peak_5min: end_time=17:02, mean_bpm=168`
- `top_5_15min_stress_windows [#1]: start=16:58, end=17:12, mean_15m_bpm=166, peak_1m_bpm=170, peak_raw_bpm=172, above_sleep_base_bpm=126`
- `top_5_15min_stress_windows [#2]: start=16:28, end=16:42, mean_15m_bpm=159, peak_1m_bpm=164, peak_raw_bpm=167, above_sleep_base_bpm=120`
- `top_5_15min_stress_windows [#3]: start=18:15, end=18:29, mean_15m_bpm=78.6, peak_1m_bpm=84.3, peak_raw_bpm=91, above_sleep_base_bpm=39.1`
- `top_5_15min_stress_windows [#4]: start=18:46, end=19:00, mean_15m_bpm=77.1, peak_1m_bpm=85.5, peak_raw_bpm=90, above_sleep_base_bpm=37.6`
- `top_5_15min_stress_windows [#5]: start=12:37, end=12:51, mean_15m_bpm=74.7, peak_1m_bpm=88.3, peak_raw_bpm=94, above_sleep_base_bpm=35.2`
- `hourly_breakdown [#1]: hour_est=00:00, n_mins=60, mean_bpm=41.8, min_bpm=38, max_bpm=79, p90_bpm=47.1`
- `hourly_breakdown [#2]: hour_est=01:00, n_mins=60, mean_bpm=41.4, min_bpm=38, max_bpm=75, p90_bpm=44.2`
- `hourly_breakdown [#3]: hour_est=02:00, n_mins=60, mean_bpm=40.8, min_bpm=37, max_bpm=74, p90_bpm=45.6`
- `hourly_breakdown [#4]: hour_est=03:00, n_mins=60, mean_bpm=39.2, min_bpm=37, max_bpm=47, p90_bpm=40.3`
- `hourly_breakdown [#5]: hour_est=04:00, n_mins=60, mean_bpm=41.2, min_bpm=37, max_bpm=71, p90_bpm=43.8`
- `hourly_breakdown [#6]: hour_est=05:00, n_mins=60, mean_bpm=39.6, min_bpm=37, max_bpm=68, p90_bpm=41.6`
- `hourly_breakdown [#7]: hour_est=06:00, n_mins=60, mean_bpm=40.4, min_bpm=37, max_bpm=79, p90_bpm=43.3`
- `hourly_breakdown [#8]: hour_est=07:00, n_mins=60, mean_bpm=41.8, min_bpm=37, max_bpm=80, p90_bpm=48.5`
- `hourly_breakdown [#9]: hour_est=08:00, n_mins=29, mean_bpm=53.4, min_bpm=39, max_bpm=95, p90_bpm=61.9`

</details>

---

## Post-Run Heart Rate Recovery (HRR)

**Module:** `fitness_health.physiology.analyze_post_run_hrr` | **Status:** `success` | **Duration:** `9.2s`

- **Question:** How quickly does my heart rate drop 1 minute and 2 minutes after finishing a run (Heart Rate Recovery — a key cardiovascular fitness marker)?
- **Data Used:** Recent 2025–2026 Garmin runs matched against 2-second Pixel Watch HR windows immediately after run end.
- **How the Model Works:** Computes aerobic cardiac drift during each run plus exact 60-second (HRR-60) and 120-second (HRR-120) heart-rate drop post-finish.

> **What the Results Mean:** Tracks cardiovascular recovery speed (e.g., 16–25 bpm drop at 120s on brisk efforts vs. slower cooldowns after high-drift runs of 7–8.5% cardiac drift), offering a sensitive marker of aerobic conditioning and heat/fatigue load.

### Generated Figures

![pixel post run hrr](figures/physiology/analyze_post_run_hrr__pixel_post_run_hrr.png)

<details>
<summary>Supporting technical metrics (12 lines)</summary>

- `runs [2025-10-01]: date=2025-10-01, dist_mi=5.01, pace=9.45, garmin_avg_hr=153, end_hr=160, drift_pct=3.39, hrr_120s=15.9`
- `runs [2025-10-04]: date=2025-10-04, dist_mi=1.28, pace=10.5, garmin_avg_hr=159, end_hr=167, drift_pct=5.89, hrr_120s=24.9`
- `runs [2025-10-07]: date=2025-10-07, dist_mi=5.02, pace=9.14, garmin_avg_hr=155, end_hr=162, drift_pct=4.92, hrr_120s=2.4`
- `runs [2025-10-08]: date=2025-10-08, dist_mi=4.62, pace=9.45, garmin_avg_hr=155, end_hr=164, drift_pct=8.46, hrr_60s=4.3`
- `runs [2025-10-14]: date=2025-10-14, dist_mi=5.04, pace=9.03, garmin_avg_hr=158, end_hr=159, drift_pct=6.95, hrr_60s=-0.1`
- `runs [2026-10-03]: date=2026-10-03, dist_mi=5.03, pace=8.47, garmin_avg_hr=166, end_hr=171, drift_pct=7.38, hrr_120s=57.2`
- `runs [2026-10-04]: date=2026-10-04, dist_mi=5.21, pace=8.71, garmin_avg_hr=157, end_hr=163, drift_pct=4.44, hrr_60s=21.4`
- `runs [2026-10-08]: date=2026-10-08, dist_mi=5.2, pace=9.37, garmin_avg_hr=151, end_hr=156, drift_pct=4.34, hrr_120s=42.6`
- `runs [2026-10-15]: date=2026-10-15, dist_mi=4.25, pace=9.35, garmin_avg_hr=155, end_hr=160, drift_pct=3.24, hrr_60s=14.4`
- `runs [2026-10-20]: date=2026-10-20, dist_mi=5, pace=8.95, garmin_avg_hr=155, end_hr=158, drift_pct=7.19, hrr_120s=47.7`
- `runs [2026-10-25]: date=2026-10-25, dist_mi=5, pace=9.08, garmin_avg_hr=162, end_hr=167, drift_pct=3.25, hrr_120s=25.7`
- `runs [2026-11-20]: date=2026-11-20, dist_mi=5.01, pace=9.44, garmin_avg_hr=160, end_hr=169, drift_pct=4.92, hrr_120s=41.4`

</details>

---

## Body Composition vs. Running Performance & VO2 Max

**Module:** `fitness_health.physiology.run_body_composition_performance` | **Status:** `success` | **Duration:** `7.0s`

- **Question:** What is your optimal weight and body-fat sweet spot for VO2 Max, running pace, efficiency, and autonomic recovery?
- **Data Used:** 115 observed weight days (2015–2026, range 178.0–197.3 lb, latest 185.3 lb) and 91 body-fat days (2019–2026, latest 13.9%) merged with Garmin VO2 Max, 246 Garmin runs, and WHOOP daily recovery.
- **How the Model Works:** Interpolates body composition within 45-day windows, fits HR-controlled HC3 OLS for pace per pound and VO2 Max sensitivity, and compares physiological sweet spots across 5 weight tiers.

> **What the Results Mean:** You already sit right inside your optimal lean window (latest 185.3 lb, 13.9% body fat): 183–189 lb delivers your highest HRV (146.0 ms at 186–189 lb), lowest RHR (36.7 bpm), and peak Running Efficiency (EF 1.125 at 183–186 lb). Within your lean range, small weight fluctuations have no meaningful penalty on VO2 Max (r = −0.061, p = 0.42) or HR-controlled pace (+1.12 sec/mi per lb, p = 0.49). Honest data caveat: raw historical body-fat % shows an artificial positive correlation with VO2 Max due to an older scale calibration era (~27% vs. 13.9% modern smart scale).

### Generated Figures

![body composition performance](figures/physiology/run_body_composition_performance__body_composition_performance.png)

<details>
<summary>Supporting technical metrics (12 lines)</summary>

- `=== BODY COMPOSITION (WEIGHT & BODY FAT %) VS. PERFORMANCE ===`
- `Observed Weight: n=115 (2015-04-07 to 2026-11-21), mean=188.0 lb, range=178.0–197.3 lb, latest=185.3 lb`
- `Observed Body Fat: n=91 (2019-06-27 to 2026-11-21), mean=15.5%, range=12.0–27.7%, latest=13.9%`
- `Weight -> Garmin VO2 Max (n=179): r=-0.061 (p=0.4171), slope=-0.043 VO2/lb`
- `Body Fat % -> Garmin VO2 Max (n=107): r=+0.671 (p=0.0000), slope=+0.123 VO2/%BF`
- `Weight -> Running Pace (HR-controlled, n=246 runs): +1.12 sec/mi per +1 lb (p=0.4948) | Weight-EF r=-0.029 (p=0.6505)`
- `Body Fat % -> Running Pace (HR-controlled, n=136 runs): -2.92 sec/mi per +1% BF (p=0.0000)`
- `<183 lb (n= 137d): VO2= nan, Rec=71.6%, HRV=138.5ms, RHR=39.9, EF=nan`
- `183–186 lb (n= 216d): VO2=50.5, Rec=72.2%, HRV=142.4ms, RHR=38.4, EF=1.125`
- `186–189 lb (n= 131d): VO2=50.5, Rec=72.9%, HRV=146.0ms, RHR=36.7, EF=1.090`
- `189–192 lb (n= 349d): VO2=51.6, Rec=71.6%, HRV=141.1ms, RHR=40.3, EF=1.124`
- `192+ lb (n= 122d): VO2=50.4, Rec=72.5%, HRV=142.6ms, RHR=37.8, EF=1.100`

</details>

---

## 5-Way Nutrition Analytics Suite

**Module:** `fitness_health.physiology.run_nutrition_5way` | **Status:** `success` | **Duration:** `5.3s`

- **Question:** How do calories, macros, sodium, fiber, and late-night eating relate to next-night sleep duration and next-day WHOOP recovery?
- **Data Used:** 186–192 matched nutrition + WHOOP days (127 Macroscope + 65 Google Health nutrition days).
- **How the Model Works:** Runs a 5-way analytics suite: sleep/recovery correlations, late-eating (>8 PM) comparisons, macro ratios, meal-pattern clusters, and outlier days.

> **What the Results Mean:** Adequate daily energy and carbohydrate intake correlate modestly and positively with longer next-night sleep (kcal r = +0.199, p = 0.0065; carbs r = +0.199, p = 0.0064; protein r = +0.174, p = 0.0175), indicating that severe under-fueling can shorten sleep.

### Generated Figures

![nut5 performance form](figures/physiology/run_nutrition_5way__nut5_performance_form.png)

![nut5 sleep recovery hr](figures/physiology/run_nutrition_5way__nut5_sleep_recovery_hr.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `source_counts: macroscope=127, google_health=65`
- `1_sleep_correlations · next_sleep_hrs · kcal: r=0.199, p=0.0065, n=186`
- `1_sleep_correlations · next_sleep_hrs · protein_g: r=0.174, p=0.0175, n=186`
- `1_sleep_correlations · next_sleep_hrs · carbs_g: r=0.199, p=0.0064, n=186`
- `1_sleep_correlations · next_sleep_hrs · fat_g: r=0.163, p=0.0263, n=186`
- `1_sleep_correlations · next_sleep_hrs · fiber_g: r=0.192, p=0.0087, n=186`
- `1_sleep_correlations · next_sleep_hrs · sugar_g: r=0.185, p=0.0116, n=186`
- `1_sleep_correlations · next_sleep_hrs · sodium_mg: r=0.027, p=0.719, n=186`
- `1_sleep_correlations · next_sleep_hrs · last_meal_hr: r=0.068, p=0.353, n=186`
- `1_sleep_correlations · next_deep_min · kcal: r=-0.022, p=0.769, n=186`
- `1_sleep_correlations · next_deep_min · protein_g: r=-0.093, p=0.205, n=186`
- `1_sleep_correlations · next_deep_min · carbs_g: r=0.059, p=0.424, n=186`
- `1_sleep_correlations · next_deep_min · fat_g: r=-0.054, p=0.464, n=186`
- `1_sleep_correlations · next_deep_min · fiber_g: r=0.073, p=0.325, n=186`
- `1_sleep_correlations · next_deep_min · sugar_g: r=0.059, p=0.427, n=186`
- `1_sleep_correlations · next_deep_min · sodium_mg: r=-0.008, p=0.917, n=186`
- `1_sleep_correlations · next_deep_min · last_meal_hr: r=0.012, p=0.874, n=186`
- `1_sleep_correlations · next_rem_min · kcal: r=0.11, p=0.136, n=186`

</details>

---

## Personal Optimal Meal Playbook & Recommender

**Module:** `fitness_health.physiology.run_optimal_meal_playbook` | **Status:** `success` | **Duration:** `11.2s`

- **Question:** Which exact meals from my own history score highest across protein density, fiber, low sodium, glycemic stability, and next-morning recovery?
- **Data Used:** 617 Macroscope logged meals (70 directly paired with Dexcom Stelo CGM windows + next-day WHOOP recovery/RHR).
- **How the Model Works:** Computes a 0–100 composite Meal Health Score combining protein-per-kcal, fiber density, sodium moderation, CGM peak spike penalty, and next-day recovery delta, then ranks the top repeatable winners per meal slot.

> **What the Results Mean:** Mean meal score is 52.6 (top decile ≥68.8). Your highest-scoring repeatable blueprint: Breakfast — Chobani protein yogurt + berries (78.5; 335 kcal, 28g protein, 7g fiber, 350 mg Na); Lunch — seasoned home-cooked chicken bowl (82.8; 495 kcal, 44g P, 11g fiber) or pan-seared salmon (80.4); Dinner — seared salmon + complex carbs (80.0; 34g P, 490 mg Na); Snack — chocolate protein shake (82.6; 25g P, 250 mg Na, only +4.7 mg/dL CGM spike).

### Generated Figures

![optimal meal playbook](figures/physiology/run_optimal_meal_playbook__optimal_meal_playbook.png)

<details>
<summary>Supporting technical metrics (16 lines)</summary>

- `top_by_slot · breakfast [2026-04-16]: date=2026-04-16, meal=High-protein breakfast consisting of a Chobani pro, score=78.5, kcal=335, protein_g=28, fiber_g=7, sodium_mg=350`
- `top_by_slot · breakfast [2026-04-15]: date=2026-04-15, meal=A high-protein snack consisting of one 150g contai, score=76.2, kcal=202, protein_g=22, fiber_g=8, sodium_mg=116`
- `top_by_slot · breakfast [2026-04-17]: date=2026-04-17, meal=A high-protein breakfast featuring a Chobani Compl, score=74.3, kcal=355, protein_g=30.3, fiber_g=8.5, sodium_mg=332`
- `top_by_slot · lunch [2026-02-06]: date=2026-02-06, meal=Analysis of a balanced home-cooked meal consisting, score=82.8, kcal=495, protein_g=44, fiber_g=11, sodium_mg=850`
- `top_by_slot · lunch [2026-05-05]: date=2026-05-05, meal=Analysis of a home-cooked balanced meal featuring , score=80.4, kcal=545, protein_g=38, fiber_g=6, sodium_mg=320`
- `top_by_slot · lunch [2026-04-29]: date=2026-04-29, meal=A meal consisting of cheese and spinach ravioli to, score=78.3, kcal=590, protein_g=57, fiber_g=4, sodium_mg=700`
- `top_by_slot · dinner [2026-04-27]: date=2026-04-27, meal=A well-balanced meal featuring a lean protein (sea, score=80, kcal=495, protein_g=34, fiber_g=7, sodium_mg=490`
- `top_by_slot · dinner [2026-05-04]: date=2026-05-04, meal=A nutritionally balanced meal consisting of a sear, score=77.6, kcal=610, protein_g=35, fiber_g=9.5, sodium_mg=295`
- `top_by_slot · dinner [2026-04-19]: date=2026-04-19, meal=Homemade meal consisting of white rice topped with, score=77, kcal=965, protein_g=65, fiber_g=11, sodium_mg=681`
- `top_by_slot · snack [2026-01-15]: date=2026-01-15, meal=Analysis of a chocolate protein shake or smoothie , score=82.6, kcal=150, protein_g=25, fiber_g=1, sodium_mg=250`
- `top_by_slot · snack [2026-01-21]: date=2026-01-21, meal=Analysis of a chocolate-colored smoothie or protei, score=78.9, kcal=200, protein_g=25, fiber_g=1, sodium_mg=180`
- `top_by_slot · snack [2026-01-26]: date=2026-01-26, meal=Scanned from Nutrition Label, score=77.5, kcal=140, protein_g=20, fiber_g=4, sodium_mg=350`
- `lowest_scoring_examples [2026-01-22]: date=2026-01-22, meal=A healthy homemade meal consisting of a bowl of tr, score=16.6, sodium_mg=1.3e+03, protein_g=14.5`
- `lowest_scoring_examples [2026-01-12]: date=2026-01-12, meal=A lunch plate consisting of half a grilled turkey , score=19, sodium_mg=1.16e+03, protein_g=21`
- `lowest_scoring_examples [2026-01-31]: date=2026-01-31, meal=Analysis of a hot chocolate with whipped cream and, score=20.3, sodium_mg=535, protein_g=19`
- `lowest_scoring_examples [2026-01-12]: date=2026-01-12, meal=Visual analysis of a dense slice of chocolate cake, score=23, sodium_mg=150, protein_g=2.5`

</details>

---

## Overnight SpO2, Respiratory Rate & Skin-Temp Stability

**Module:** `fitness_health.physiology.run_overnight_spo2_biometrics` | **Status:** `success` | **Duration:** `4.8s`

- **Question:** How stable is your overnight blood oxygen (SpO2), breathing rate, and skin temperature — and what triggers spikes or dips?
- **Data Used:** 25,915 high-resolution overnight Pixel Watch SpO2 readings (74 nights, Oct–Dec 2026) paired with 1,528 nights of WHOOP SpO2, Respiratory Rate, Skin Temperature, and 1,089 journaled nights.
- **How the Model Works:** Computes nightly Pixel SpO2 distributions (<92% and <90% dip percentages, 5th percentile) and cross-sensor agreement with WHOOP, then fits HC3 OLS on WHOOP breathing rate, skin temp, and SpO2 across alcohol, late meals, high strain, stress, and illness.

> **What the Results Mean:** Overnight oxygenation is very healthy: Pixel Watch averages 94.80% (only 0.52% of time <90%, 3.70% <92%, nightly P05 = 92.43%) and WHOOP averages 96.19% (±1.29%). Cross-sensor note: Pixel reads 1.66% lower than WHOOP with near-zero night-to-night correlation (r = +0.009), showing minor daily wrist-SpO2 jiggles are mostly optical noise. By contrast, WHOOP Respiratory Rate and Skin Temp are crisp physiological signals: late meals are the #1 breathing-rate trigger (+0.364 rpm, p < 0.0001), followed by high strain (+0.138 rpm, p < 0.0001), while illness cleanly spikes Skin Temp (+0.142°C, p = 0.021).

### Generated Figures

![overnight spo2 biometrics](figures/physiology/run_overnight_spo2_biometrics__overnight_spo2_biometrics.png)

<details>
<summary>Supporting technical metrics (7 lines)</summary>

- `=== OVERNIGHT SpO2, RESPIRATORY RATE & SKIN-TEMP STABILITY ===`
- `Pixel High-Res SpO2: 25,915 readings across 74 nights | Mean=94.80% | Nightly P05=92.43% | Min=90.38% | % time <92%=3.70% | % time <90%=0.52%`
- `Pixel vs WHOOP Overlap (n=74 nights): Pixel Mean (94.79%) vs WHOOP SpO2 (96.45%), r=+0.009 (p=0.9397) | Pixel P05 -> Recovery r=-0.038 (p=0.7480)`
- `WHOOP 4-Year Baselines (n=1528 nights): SpO2=96.19% (±1.29) | Resp Rate=15.30 rpm (±0.45) | Skin Temp=34.08°C (±0.51)`
- `Resp Rate (rpm) -> alcohol: +0.026 (p=0.404) | late_meal: +0.364 (p=0.000) | high_strain: +0.138 (p=0.000) | stress: -0.298 (p=0.000) | sick: -0.090 (p=0.273)`
- `Skin Temp (°C) -> alcohol: +0.009 (p=0.802) | late_meal: -0.089 (p=0.294) | high_strain: +0.012 (p=0.722) | stress: -0.045 (p=0.158) | sick: +0.142 (p=0.021)`
- `WHOOP SpO2 (%) -> alcohol: -0.132 (p=0.146) | late_meal: -0.229 (p=0.355) | high_strain: +0.131 (p=0.108) | stress: +0.431 (p=0.000) | sick: -0.149 (p=0.416)`

</details>

---

## Pixel Watch 2-Second HR 6-Model Suite

**Module:** `fitness_health.physiology.run_pixel_2s_6models` | **Status:** `success` | **Duration:** `36.2s`

- **Question:** What hidden autonomic patterns live inside 463k+ 2-second heart-rate samples (micro-kinetics of stress spikes, cooldown slopes, and jitter)?
- **Data Used:** Multi-day 2-second Pixel Watch HR streams (latest 7-day window in health.db / Google Health).
- **How the Model Works:** Runs 6 high-frequency signal/ML models: non-workout spike detection (>74.5 bpm threshold), spike rise-rate & cooldown-slope clustering, beat-to-beat jitter, and circadian decomposition.

> **What the Results Mean:** Detected 22 non-workout daytime spikes clustering cleanly into two physiological signatures: gradual moderate arousal (+1.93 bpm/s rise, −1.02 bpm/min cooldown) vs. sharper sympathetic surges (+2.79 bpm/s rise, faster −1.49 bpm/min recovery).

### Generated Figures

![pixel2s cnn hawkes](figures/physiology/run_pixel_2s_6models__pixel2s_cnn_hawkes.png)

![pixel2s runs nocturnal](figures/physiology/run_pixel_2s_6models__pixel2s_runs_nocturnal.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `1_Micro_Kinetics: n_nonworkout_spikes=22, spike_threshold_bpm=74.5`
- `1_Micro_Kinetics · kinetics_clusters · 0: rise_bpm_per_s=1.93, jitter_2s_bpm=2.12, cool_slope_bpm_per_min=-1.02, peak_5m=79.6`
- `1_Micro_Kinetics · kinetics_clusters · 1: rise_bpm_per_s=2.79, jitter_2s_bpm=2.62, cool_slope_bpm_per_min=-1.49, peak_5m=81.8`
- `1_Micro_Kinetics · sample_spikes [#1]: ts=2026-12-21 13:28, peak_5m=85.6, rise_bpm_per_s=2, jitter_2s_bpm=2.23, cool_slope_bpm_per_min=-0.93`
- `1_Micro_Kinetics · sample_spikes [#2]: ts=2026-12-21 10:49, peak_5m=85.6, rise_bpm_per_s=2, jitter_2s_bpm=2.28, cool_slope_bpm_per_min=-1.08`
- `1_Micro_Kinetics · sample_spikes [#3]: ts=2026-12-19 17:20, peak_5m=85, rise_bpm_per_s=2, jitter_2s_bpm=2.4, cool_slope_bpm_per_min=-0.42`
- `1_Micro_Kinetics · sample_spikes [#4]: ts=2026-12-19 12:39, peak_5m=84.8, rise_bpm_per_s=2, jitter_2s_bpm=2.16, cool_slope_bpm_per_min=-0.32`
- `1_Micro_Kinetics · sample_spikes [#5]: ts=2026-12-22 12:52, peak_5m=84.4, rise_bpm_per_s=2, jitter_2s_bpm=2.23, cool_slope_bpm_per_min=-1.74`
- `1_Micro_Kinetics · sample_spikes [#6]: ts=2026-12-22 18:59, peak_5m=83.4, rise_bpm_per_s=2, jitter_2s_bpm=1.69, cool_slope_bpm_per_min=-0.24`
- `2_Cardiac_Drift_and_HRR [2026-12-19 (running)]: date=2026-12-19 (running), dist_mi=nan, pace=nan, first_half_hr=156, second_half_hr=164, cardiac_drift_bpm=8.5, cardiac_drift_pct=5.42`
- `2_Cardiac_Drift_and_HRR [2026-12-22 (running)]: date=2026-12-22 (running), dist_mi=nan, pace=nan, first_half_hr=156, second_half_hr=163, cardiac_drift_bpm=7.1, cardiac_drift_pct=4.54`
- `3_Hawkes_Stress_Process: n_stress_onsets=66, threshold_bpm=77.2, baseline_rate_mu_per_hr=0.195, excitation_alpha=0.712, decay_beta_per_hr=1.14, branching_ratio_contagion_pct=62.8, excitation_half_life_min=36.7`
- `4_and_6_Nocturnal_Arousals_Nadir [2026-12-18]: date=2026-12-18, n_samples_2s=8383, micro_arousals=18, nadir_5m_bpm=37, overnight_median_bpm=39, overnight_2s_jitter=0.99, recovery_score=83`
- `4_and_6_Nocturnal_Arousals_Nadir [2026-12-19]: date=2026-12-19, n_samples_2s=8415, micro_arousals=15, nadir_5m_bpm=37.7, overnight_median_bpm=40, overnight_2s_jitter=0.91, recovery_score=85`
- `4_and_6_Nocturnal_Arousals_Nadir [2026-12-20]: date=2026-12-20, n_samples_2s=9290, micro_arousals=37, nadir_5m_bpm=39.1, overnight_median_bpm=46, overnight_2s_jitter=1.72, recovery_score=66`
- `4_and_6_Nocturnal_Arousals_Nadir [2026-12-21]: date=2026-12-21, n_samples_2s=8649, micro_arousals=19, nadir_5m_bpm=38.7, overnight_median_bpm=42, overnight_2s_jitter=1.12, recovery_score=81`
- `4_and_6_Nocturnal_Arousals_Nadir [2026-12-22]: date=2026-12-22, n_samples_2s=8396, micro_arousals=18, nadir_5m_bpm=37.1, overnight_median_bpm=39, overnight_2s_jitter=0.89, recovery_score=71`
- `5_1DCNN_Patch_AE: n_15m_patches=441, recon_mse_norm=0.146`

</details>

---

## Running Race-Time & Aerobic Threshold Predictor

**Module:** `fitness_health.physiology.run_race_time_predictor` | **Status:** `success` | **Duration:** `2.3s`

- **Question:** Based on 1,009 Garmin runs and my Blended VO2 Max (50.4 / Peak 53.0), what is my lactate threshold pace and true 5K–Marathon race potential?
- **Data Used:** 1,009 qualifying Garmin runs totaling 5,106.5 miles (2020–2026) paired with Garmin & Pixel VO2 Max history and heart-rate zones.
- **How the Model Works:** Estimates aerobic Lactate Threshold (LT) pace from pace-vs-HR efficiency curves, computes Daniels VDOT race equivalents at current (50.4) and peak (53.0) VO2 Max, and compares them against observed training PRs.

> **What the Results Mean:** Estimated Lactate Threshold pace is 8:44/mi. At your current Blended VO2 Max (50.4), Daniels VDOT aerobic potential is 19:48 5K (6:22/mi), 41:03 10K, 1:30:53 Half, and 3:09:23 Marathon (climbing to 18:58 5K / 1:27:01 Half / 3:01:31 Marathon at your Peak VO2 of 53.0). Comparing against observed training PRs (24:01 5K, 48:07 10K, 1:46:52 Half) confirms substantial aerobic ceiling headroom if you ever target a dedicated race-pace speed block.

### Generated Figures

![race time and threshold](figures/physiology/run_race_time_predictor__race_time_and_threshold.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `predicted_races_blended_vo2 · 5K: time=19:48, pace=6:22/mi`
- `predicted_races_blended_vo2 · 10K: time=41:03, pace=6:36/mi`
- `predicted_races_blended_vo2 · Half Marathon: time=1:30:53, pace=6:56/mi`
- `predicted_races_blended_vo2 · Marathon: time=3:09:23, pace=7:13/mi`
- `predicted_races_peak_vo2 · 5K: time=18:58, pace=6:06/mi`
- `predicted_races_peak_vo2 · 10K: time=39:19, pace=6:20/mi`
- `predicted_races_peak_vo2 · Half Marathon: time=1:27:01, pace=6:38/mi`
- `predicted_races_peak_vo2 · Marathon: time=3:01:31, pace=6:55/mi`
- `observed_training_prs · 5K (3.0–3.5mi): date=2021-05-25, dist_mi=3.13, pace=7:41/mi, duration=24:01, avg_hr=165`
- `observed_training_prs · 10K (6.0–6.6mi): date=2021-02-03, dist_mi=6.1, pace=7:53/mi, duration=48:07, avg_hr=155`
- `observed_training_prs · Half (12.8–13.6mi): date=2022-11-19, dist_mi=13.1, pace=8:10/mi, duration=1:46:52, avg_hr=169`
- `observed_training_prs · Marathon (25.5+mi): date=2021-03-27, dist_mi=26.2, pace=10:44/mi, duration=4:41:50, avg_hr=156`
- `annual_progression · 2020: n_runs=134, total_mi=628, avg_pace=9.56, avg_hr=151, avg_ef=1.13, avg_cadence=162`
- `annual_progression · 2021: n_runs=185, total_mi=1.09e+03, avg_pace=9.37, avg_hr=155, avg_ef=1.12, avg_cadence=164`
- `annual_progression · 2022: n_runs=245, total_mi=1.36e+03, avg_pace=9.66, avg_hr=150, avg_ef=1.11, avg_cadence=165`
- `annual_progression · 2023: n_runs=190, total_mi=926, avg_pace=9.81, avg_hr=152, avg_ef=1.09, avg_cadence=162`
- `annual_progression · 2024: n_runs=126, total_mi=560, avg_pace=9.86, avg_hr=154, avg_ef=1.06, avg_cadence=161`
- `annual_progression · 2025: n_runs=114, total_mi=464, avg_pace=9.91, avg_hr=154, avg_ef=1.06, avg_cadence=155`

</details>

---

## 3-Wearable Sensor Calibration & Agreement Audit

**Module:** `fitness_health.physiology.run_sensor_calibration_audit` | **Status:** `success` | **Duration:** `4.0s`

- **Question:** How closely do WHOOP, Garmin, and Pixel Watch agree on the exact same days — and why did Pixel VO2 (52.6) recently look higher than Garmin (48.2)?
- **Data Used:** Same-day overlapping observations across all three wearables: VO2 Max (n = 17 exact shared days), RHR (n = 1,125 days), HRV (n = 458 days), and Steps (n = 35 days).
- **How the Model Works:** Bland-Altman agreement analysis computing Pearson correlation (r), mean bias, Mean Absolute Error (MAE), and 95% limits of agreement between each wearable pair.

> **What the Results Mean:** Major discovery: On exact same-day overlaps (n = 17), Garmin and Pixel VO2 Max agree remarkably closely (r = +0.808, p = 8.6e-5, bias +0.05, MAE = 0.19)! The apparent gap between latest Pixel (52.6) and Garmin (48.2) is purely a timestamp artifact: Pixel last recorded VO2 on Oct 6 at peak late-summer fitness, while Garmin updated Dec 5 after lower late-autumn mileage. Across autonomic metrics, WHOOP reads −1.88 bpm lower RHR (r = 0.634) and +10.34 ms higher HRV than Pixel Watch, while Pixel logs +3,072 more daily steps than Garmin (r = 0.924) due to 24/7 wrist wear.

### Generated Figures

![sensor calibration audit](figures/physiology/run_sensor_calibration_audit__sensor_calibration_audit.png)

<details>
<summary>Supporting technical metrics (7 lines)</summary>

- `vo2_consensus: garmin_latest=48.2, garmin_peak=53, garmin_avg=48.7, pixel_latest=52.6, pixel_peak=52.6, pixel_avg=49.4, blended_latest_avg=50.4`
- `device_agreement · RHR_WHOOP_vs_Pixel: n=1125, mean_a=39.7, mean_b=41.6, bias_a_minus_b=-1.88, sd_diff=2.56, mae=1.88, pearson_r=0.634`
- `device_agreement · RHR_WHOOP_vs_Garmin: n=130, mean_a=40.7, mean_b=54.6, bias_a_minus_b=-13.9, sd_diff=29.7, mae=16.5, pearson_r=-0.102`
- `device_agreement · RHR_Pixel_vs_Garmin: n=39, mean_a=43.6, mean_b=90.4, bias_a_minus_b=-46.8, sd_diff=31.7, mae=47.3, pearson_r=0.319`
- `device_agreement · HRV_WHOOP_vs_Pixel: n=458, mean_a=141, mean_b=131, bias_a_minus_b=10.3, sd_diff=20, mae=11, pearson_r=0.154`
- `device_agreement · VO2_Garmin_vs_Pixel_ExactDay: n=17, mean_a=48.2, mean_b=48.2, bias_a_minus_b=0.05, sd_diff=0.23, mae=0.19, pearson_r=0.808`
- `device_agreement · Steps_Garmin_vs_Pixel: n=35, mean_a=3.21e+03, mean_b=6.28e+03, bias_a_minus_b=-3.07e+03, sd_diff=1.59e+03, mae=3.07e+03, pearson_r=0.924`

</details>

---

## HR & Power Training Zone Distribution (80/20 Audit)

**Module:** `fitness_health.physiology.run_training_zone_distribution` | **Status:** `success` | **Duration:** `5.1s`

- **Question:** How do Garmin HR Zones 1–5 compare to your true physiological zones, which zone drives forward VO2 Max gains, and how does the optimal mix shift from 15 mi/wk up to 25+, 30+, 35+, and 40+ mi/wk?
- **Data Used:** 1,013 Garmin runs (800.7 hours) with HR Zones 1–5 and 558 runs with Running Power Zones 1–5, linked to forward 28-day VO2 Max changes (n=263 weeks) and single-run WHOOP recovery across mileage tiers (<12 through 40+ mi/wk).
- **How the Model Works:** Maps personal Garmin HR/pace bands against Karvonen %HRR (RHR ~40, Max ~185), fits reverse-causality-free forward 28-day ΔVO2 OLS holding baseline VO2 constant, compares single-run next-morning recovery cost, and stratifies by weekly mileage (<12, 12–18, 18–25, 25+, 30+, 35+, and 40+ peak weeks).

> **What the Results Mean:** Because your elite 40 bpm RHR widens your Heart Rate Reserve, Garmin's default %MaxHR labels your steady aerobic sweet spot (148–158 bpm, 9:35–9:49/mi) as 'Zone 3' — even though Power Zones rate 50.5% of the same runs as Easy and single Z3 runs cost virtually identical next-day RHR (+0.95 vs +0.80 bpm) to Z2. Removing reverse causality, Garmin Z3 is your #1 forward VO2 Max driver (+0.137 VO2 pts/hr, p < 0.0001). Mileage changes the optimal mix dramatically: at ~15 mi/wk (12–18), slow Z1–Z2 alone is under-stimulating (VO2 46.2 vs 49.9 on Z3-centered blocks). Above 18–25+ mi/wk, VO2 breaks 50+ (50.2 at 25+, 50.8 at 30+, 52.0 at 35+, 51.5 on 40+ peak weeks) AND recovery rises to 70–80% because your Hard Z4–Z5 share naturally drops to ~10–14% (keeping 86–90% Easy + Steady Z3).

### Generated Figures

![training zone distribution](figures/physiology/run_training_zone_distribution__training_zone_distribution.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `=== HR & POWER TRAINING ZONE DISTRIBUTION, FORWARD VO2 & MILEAGE-TIER AUDIT ===`
- `All Runs (n=1013, 800.7 hrs): Z1=3.7%, Z2=31.7%, Z3=49.3%, Z4=13.9%, Z5=1.4%`
- `3-Zone Split: Easy (Z1–Z2) = 35.4% | Steady Garmin Z3 = 49.3% | Hard (Z4–Z5) = 15.3%`
- `Power Zones (n=558 runs): Easy (P1–P2) = 50.5% | Moderate (P3) = 34.7% | Hard (P4–P5) = 14.8%`
- `--- Personal Garmin Zone HR & Pace Profile (Karvonen Note: RHR ~40, Max ~185) ---`
- `Zone 1 dominant (n= 9): Median HR=131.0 bpm (120–146), Median Pace=11:10/mi, EF=1.077, Dist=3.4 mi`
- `Zone 2 dominant (n=288): Median HR=148.0 bpm (143–154), Median Pace=9:45/mi, EF=1.104, Dist=4.6 mi`
- `Zone 3 dominant (n=590): Median HR=153.0 bpm (147–159), Median Pace=9:35/mi, EF=1.095, Dist=5.1 mi`
- `Zone 4 dominant (n=118): Median HR=161.0 bpm (155–165), Median Pace=9:02/mi, EF=1.102, Dist=5.5 mi`
- `Zone 5 dominant (n= 8): Median HR=167.5 bpm (160–172), Median Pace=8:40/mi, EF=1.108, Dist=6.8 mi`
- `2020: Easy(Z1-2)= 18.4% | Z3= 42.2% | Hard(Z4-5)= 39.4% (101.2h)`
- `2021: Easy(Z1-2)= 44.5% | Z3= 42.4% | Hard(Z4-5)= 13.1% (165.9h)`
- `2022: Easy(Z1-2)= 38.2% | Z3= 48.2% | Hard(Z4-5)= 13.6% (209.1h)`
- `2023: Easy(Z1-2)= 31.5% | Z3= 57.7% | Hard(Z4-5)= 10.8% (146.7h)`
- `2024: Easy(Z1-2)= 45.5% | Z3= 49.2% | Hard(Z4-5)= 5.3% ( 91.1h)`
- `2025: Easy(Z1-2)= 29.9% | Z3= 58.5% | Hard(Z4-5)= 11.6% ( 74.8h)`
- `2026: Easy(Z1-2)= 9.2% | Z3= 60.4% | Hard(Z4-5)= 30.4% ( 11.9h)`
- `Zone 2 Easy (n=125, 4.5mi @ 9:49/mi): NextRec=68.0%, ΔRHR=+0.80 bpm, ΔHRV=-1.7 ms`

</details>

---

## Outdoor vs. Treadmill & Hill/Elevation Biomechanics

**Module:** `fitness_health.physiology.run_treadmill_hills_biomechanics` | **Status:** `success` | **Duration:** `4.6s`

- **Question:** How does treadmill running compare to outdoor running on cadence, ground contact time, efficiency, and recovery — and how much do hills slow you down?
- **Data Used:** 758 outdoor runs and 241 treadmill runs from Garmin (545 with full GCT, cadence, stride, vertical oscillation, and power) plus 755 outdoor runs with elevation gain and Grade-Adjusted Pace (GAP).
- **How the Model Works:** Welch t-tests and HR+distance-controlled HC3 OLS comparing Treadmill vs. Outdoor biomechanics, plus elevation-gain regression and flat/rolling/hilly/steep tier comparisons.

> **What the Results Mean:** Hotel and gym treadmill runs are 100% legitimate aerobic training: controlling for HR and distance, treadmill running produces identical aerobic efficiency (EF 1.10 vs. 1.10), higher cadence (+2.27 spm, p < 0.0001), shorter ground contact time (−3.9 ms, p = 0.001), and −2.5 bpm lower average HR (p < 0.0001), with slightly more vertical bounce (+0.54 cm). On outdoor hills, every +100 ft/mi of elevation gain slows HR-controlled pace by +52.3 sec/mi (p < 0.0001) and lowers cadence from 163.3 spm (flat) to 152.0 spm (steep 110+ ft/mi).

### Generated Figures

![treadmill hills biomechanics](figures/physiology/run_treadmill_hills_biomechanics__treadmill_hills_biomechanics.png)

<details>
<summary>Supporting technical metrics (17 lines)</summary>

- `=== OUTDOOR VS. TREADMILL & HILL/ELEVATION BIOMECHANICS ===`
- `Pace (min/mi) : Outdoor= 9.66 vs Treadmill= 9.77 | Δ(Tread-Out)= +0.11 (p=0.0547)`
- `Avg HR (bpm) : Outdoor=153.07 vs Treadmill=150.57 | Δ(Tread-Out)= -2.50 (p=0.0000) ***`
- `Running EF : Outdoor= 1.10 vs Treadmill= 1.10 | Δ(Tread-Out)= +0.00 (p=0.4644)`
- `Cadence (spm) : Outdoor=162.10 vs Treadmill=161.76 | Δ(Tread-Out)= -0.34 (p=0.2431)`
- `Stride (cm) : Outdoor=103.53 vs Treadmill=104.94 | Δ(Tread-Out)= +1.41 (p=0.1845)`
- `Ground Contact (ms) : Outdoor=286.56 vs Treadmill=284.07 | Δ(Tread-Out)= -2.49 (p=0.0221) *`
- `Vert Osc (cm) : Outdoor= 8.93 vs Treadmill= 9.47 | Δ(Tread-Out)= +0.54 (p=0.0000) ***`
- `Power (W) : Outdoor=359.26 vs Treadmill=356.79 | Δ(Tread-Out)= -2.47 (p=0.2926)`
- `Next-Day Rec (%) : Outdoor= 70.02 vs Treadmill= 67.47 | Δ(Tread-Out)= -2.55 (p=0.0542)`
- `Δ Next-Day RHR : Outdoor= 0.75 vs Treadmill= 1.11 | Δ(Tread-Out)= +0.36 (p=0.1288)`
- `HR+Distance Controlled Treadmill vs Outdoor (n=545): Cadence +2.27 spm (p=0.0000) | GCT -3.9 ms (p=0.0011) | EF +0.0127 (p=0.1306)`
- `HR+Dist Controlled Pace Cost: +52.3 sec/mi per +100 ft/mi elevation gain (p=0.0000)`
- `Flat (<35 ft/mi) (n=572): Pace=9.56/mi, Raw EF=1.109, GAP EF=1.109, Cad=163.3`
- `Rolling (35–70) (n=124): Pace=9.87/mi, Raw EF=1.065, GAP EF=1.061, Cad=160.1`
- `Hilly (70–110) (n= 36): Pace=9.94/mi, Raw EF=1.055, GAP EF=1.048, Cad=155.6`
- `Steep (110+) (n= 23): Pace=10.55/mi, Raw EF=1.006, GAP EF=1.012, Cad=152.0`

</details>

---

## Circadian Workout Timing & Running Performance Optimizer

**Module:** `fitness_health.physiology.run_workout_timing_optimizer` | **Status:** `success` | **Duration:** `14.3s`

- **Question:** What time of day is best for me to run or exercise — both for in-run speed/efficiency and for next-morning recovery and sleep?
- **Data Used:** 984 qualifying Garmin runs (local America/New_York time) and 1,142 WHOOP workout days paired with next-morning recovery, RHR, HRV, Deep sleep, and REM sleep.
- **How the Model Works:** Compares raw and summer-heat Aerobic Efficiency Factor (speed/HR) across 6 local time windows, then runs heteroskedasticity-robust (HC3) OLS controlling for distance, pace, HR, workout strain, duration, sport type, day-of-week fixed effects, season, and baseline readiness.

> **What the Results Mean:** Your in-run speed and efficiency are remarkably steady from 6 AM to 8 PM (controlled pace differs by only ±2–6 sec/mi, p > 0.30), with Morning (<12 PM) winning in summer heat (EF 1.122 vs 1.072 midday) and recent 2025–2026 runs (9:34/mi). However, later workouts impose a clear, statistically significant overnight recovery tax across both weekdays and weekends: every +1 hour later raises next-morning RHR by +0.072 bpm (p = 0.0010; +0.097 bpm/hr on run days, p = 0.0014) and lowers HRV by −0.234 ms (p = 0.011). Identical afternoon runs (3–6 PM) raise next-day RHR +1.24 bpm (p = 0.0005) and drop HRV −3.25 ms (p = 0.011) vs. morning runs, while 8 PM+ workouts hit everything at once (−5.40% recovery, +1.67 bpm run RHR, +16.5 sec/mi slower pace, −10.5 min REM). Best window: Morning (6–12) or Midday (12–3); hard cutoff: 8 PM.

### Generated Figures

![workout timing optimizer](figures/physiology/run_workout_timing_optimizer__workout_timing_optimizer.png)

<details>
<summary>Supporting technical metrics (18 lines)</summary>

- `running_performance_by_tod · 1_Early Morning (<9am): n_runs=109, avg_dist_mi=5.06, avg_pace=9:33/mi, avg_pace_min=9.55, avg_hr=152, avg_ef=1.12, avg_cadence=163`
- `running_performance_by_tod · 2_Late Morning (9am-12pm): n_runs=143, avg_dist_mi=7.17, avg_pace=9:39/mi, avg_pace_min=9.65, avg_hr=154, avg_ef=1.09, avg_cadence=164`
- `running_performance_by_tod · 3_Midday (12-3pm): n_runs=117, avg_dist_mi=5.52, avg_pace=9:39/mi, avg_pace_min=9.66, avg_hr=154, avg_ef=1.09, avg_cadence=162`
- `running_performance_by_tod · 4_Afternoon (3-6pm): n_runs=468, avg_dist_mi=4.69, avg_pace=9:39/mi, avg_pace_min=9.65, avg_hr=152, avg_ef=1.1, avg_cadence=162`
- `running_performance_by_tod · 5_Evening (6-8pm): n_runs=105, avg_dist_mi=4.36, avg_pace=9:41/mi, avg_pace_min=9.69, avg_hr=151, avg_ef=1.11, avg_cadence=162`
- `running_performance_by_tod · 6_Night (8pm+): n_runs=42, avg_dist_mi=4.11, avg_pace=10:01/mi, avg_pace_min=10, avg_hr=150, avg_ef=1.08, avg_cadence=160`
- `summer_heat_efficiency · 1_Morning (<12pm): n=85, avg_pace=9:40/mi, avg_hr=149, avg_ef=1.12`
- `summer_heat_efficiency · 2_Midday (12-3pm): n=26, avg_pace=9:55/mi, avg_hr=153, avg_ef=1.07`
- `summer_heat_efficiency · 3_Afternoon (3-6pm): n=112, avg_pace=9:43/mi, avg_hr=152, avg_ef=1.1`
- `summer_heat_efficiency · 4_Evening (6-8pm): n=35, avg_pace=9:36/mi, avg_hr=152, avg_ef=1.11`
- `summer_heat_efficiency · 5_Night (8pm+): n=10, avg_pace=9:57/mi, avg_hr=147, avg_ef=1.1`
- `controlled_run_performance_vs_late_morning · 1_Early Morning (<9am): pace_delta_sec_per_mi=-6.1, pace_p=0.375, ef_delta=0.0064, ef_p=0.607`
- `controlled_run_performance_vs_late_morning · 3_Midday (12-3pm): pace_delta_sec_per_mi=-3.5, pace_p=0.56, ef_delta=0.0008, ef_p=0.936`
- `controlled_run_performance_vs_late_morning · 4_Afternoon (3-6pm): pace_delta_sec_per_mi=-4.1, pace_p=0.467, ef_delta=0.0081, ef_p=0.375`
- `controlled_run_performance_vs_late_morning · 5_Evening (6-8pm): pace_delta_sec_per_mi=-0.9, pace_p=0.896, ef_delta=0.0072, ef_p=0.532`
- `controlled_run_performance_vs_late_morning · 6_Night (8pm+): pace_delta_sec_per_mi=16.5, pace_p=0.0514, ef_delta=-0.0247, ef_p=0.131`
- `controlled_all_workouts_next_day_vs_morning · next_recovery_pct · 2_Midday (12-3pm): coef=-1.68, p=0.312`
- `controlled_all_workouts_next_day_vs_morning · next_recovery_pct · 3_Afternoon (3-6pm): coef=-1.37, p=0.325`

</details>
