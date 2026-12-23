# ❤️ Physiology, High-Res HR & Nutrition

> 463k+ 2-second Pixel Watch heart-rate analytics, post-run Heart Rate Recovery (HRR), and 5-way Macroscope & Google Health nutrition modeling.

- **Updated:** `2026-12-23 05:44 UTC`
- **Modules Succeeded:** `5/5`
- **Interactive HTML Version:** [`physiology_nutrition.html`](physiology_nutrition.html)
- **Companion Notebook:** [`01_data_overview_and_physiology.ipynb`](../notebooks/01_data_overview_and_physiology.ipynb)

## Module Execution Summary

| Module | Title | Status | Duration | Charts |
| :--- | :--- | :---: | :---: | :---: |
| `analyze_hr_dec9` | [High-Res HR Deep-Dive Snapshot (Dec 9)](#analyze-hr-dec9) | `success` | 15.4s | 0 |
| `analyze_hr_today` | [High-Res HR Deep-Dive Snapshot (Dec 7)](#analyze-hr-today) | `success` | 13.3s | 0 |
| `analyze_post_run_hrr` | [Post-Run Heart Rate Recovery (HRR)](#analyze-post-run-hrr) | `success` | 9.2s | 1 |
| `run_nutrition_5way` | [5-Way Nutrition Analytics Suite](#run-nutrition-5way) | `success` | 5.3s | 2 |
| `run_pixel_2s_6models` | [Pixel Watch 2-Second HR 6-Model Suite](#run-pixel-2s-6models) | `success` | 36.2s | 2 |

---

## High-Res HR Deep-Dive Snapshot (Dec 9)

**Module:** `fitness_health.physiology.analyze_hr_dec9` | **Status:** `success` | **Duration:** `15.4s`

Intraday heart-rate zones and circadian dynamics snapshot.

### Key Findings & Metrics

- `error: No HR points found for 2026-12-09`

---

## High-Res HR Deep-Dive Snapshot (Dec 7)

**Module:** `fitness_health.physiology.analyze_hr_today` | **Status:** `success` | **Duration:** `13.3s`

Intraday heart-rate dynamics and stress profile from Google Health API.

### Key Findings & Metrics

- `error: No HR points found for 2026-12-07`

---

## Post-Run Heart Rate Recovery (HRR)

**Module:** `fitness_health.physiology.analyze_post_run_hrr` | **Status:** `success` | **Duration:** `9.2s`

Computes 1-min and 2-min post-run HR recovery kinetics from 2-second Pixel HR.

### Key Findings & Metrics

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

### Generated Figures

![pixel post run hrr](figures/physiology/analyze_post_run_hrr__pixel_post_run_hrr.png)

---

## 5-Way Nutrition Analytics Suite

**Module:** `fitness_health.physiology.run_nutrition_5way` | **Status:** `success` | **Duration:** `5.3s`

Macros, meal timing (after-8pm penalty), micronutrients, clusters, and recovery links.

### Key Findings & Metrics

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

### Generated Figures

![nut5 performance form](figures/physiology/run_nutrition_5way__nut5_performance_form.png)

![nut5 sleep recovery hr](figures/physiology/run_nutrition_5way__nut5_sleep_recovery_hr.png)

---

## Pixel Watch 2-Second HR 6-Model Suite

**Module:** `fitness_health.physiology.run_pixel_2s_6models` | **Status:** `success` | **Duration:** `36.2s`

Six high-frequency signal & ML models on 458k+ 2-second Pixel Watch HR samples.

### Key Findings & Metrics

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

### Generated Figures

![pixel2s cnn hawkes](figures/physiology/run_pixel_2s_6models__pixel2s_cnn_hawkes.png)

![pixel2s runs nocturnal](figures/physiology/run_pixel_2s_6models__pixel2s_runs_nocturnal.png)
