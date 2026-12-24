<div align="center">

# 🧬 Fitness Lab

**Personal multi-wearable health science lab turning 668,513 longitudinal biometric records into causal insights, optimal training budgets, non-invasive glycemic AI, an interactive What-If Coach Simulator, and live web reports.**

[![Live Dashboard](https://img.shields.io/badge/Live_Site-GitHub_Pages-0ea5e9?style=for-the-badge&logo=githubpages&logoColor=white)](https://geoffkip.github.io/fitness_lab/)
[![Daily Cockpit](https://img.shields.io/badge/Daily-Health_Cockpit-ec4899?style=for-the-badge&logo=html5&logoColor=white)](https://geoffkip.github.io/fitness_lab/cockpit.html)
[![Analyses Passing](https://img.shields.io/badge/Analyses-67%2F67%20Passing-10b981?style=for-the-badge&logo=checkmarx&logoColor=white)](https://geoffkip.github.io/fitness_lab/)
[![Visual Charts](https://img.shields.io/badge/Charts-105%20Generated-38bdf8?style=for-the-badge&logo=plotly&logoColor=white)](reports/SUMMARY.md)
[![Blended VO2 Max](https://img.shields.io/badge/VO2%20Max%20Blended-50.4%20%7C%20Peak%2053.0-8b5cf6?style=for-the-badge&logo=strava&logoColor=white)](#-vo2-max-spotlight-garmin--pixel-watch-blended)
[![Database Rows](https://img.shields.io/badge/Multi--Wearable%20DB-668%2C513%20Rows-f59e0b?style=for-the-badge&logo=sqlite&logoColor=white)](#-personal-bests--multi-wearable-snapshot)
[![CI](https://img.shields.io/github/actions/workflow/status/geoffkip/fitness_lab/ci.yml?branch=main&style=for-the-badge&label=CI)](https://github.com/geoffkip/fitness_lab/actions/workflows/ci.yml)

![WHOOP](https://img.shields.io/badge/WHOOP-1%2C528d%20%2B%2095k%20Journal-111827?style=flat-square)
![Garmin](https://img.shields.io/badge/Garmin-6%2C295%20Workouts%20%7C%205%2C133%20mi-007cc3?style=flat-square)
![Pixel Watch](https://img.shields.io/badge/Pixel%20Watch-538k%2B%202s%20HR%20Samples-4285f4?style=flat-square)
![Dexcom Stelo](https://img.shields.io/badge/Dexcom%20Stelo-37%2C444%20CGM%20Readings-059669?style=flat-square)
![Macroscope](https://img.shields.io/badge/Macroscope-4%2C550%20Meal%20Logs-ea580c?style=flat-square)

**[🎯 Today's Daily Cockpit](https://geoffkip.github.io/fitness_lab/cockpit.html)** · **[🌐 Research Overview](https://geoffkip.github.io/fitness_lab/)** · **[📖 Plain-English Guide](https://geoffkip.github.io/fitness_lab/guide.html)** · **[📝 Master Summary](reports/SUMMARY.md)** · **[💡 Personal Insights](#-what-668513-records--67-models-revealed-about-me)** · **[⚡ Quickstart](#-quickstart)**

</div>

---

> **Privacy & Security Guarantee:** Personal SQLite databases (`health.db`), OAuth tokens (`.health_tokens/`), raw CSV exports (`*.csv`), and secrets (`.env`, `email_config.json`) are strictly excluded via [`.gitignore`](.gitignore) and never tracked in version control. Anyone cloning the repo can spin up a realistic, privacy-free synthetic database in 1 second via `fitness-health demo-db`.

---

## 🏆 VO2 Max Spotlight (Garmin + Pixel Watch Blended)

Combining **Garmin Connect** (`716` readings, 2020–2026) and **Google Health / Pixel Watch** (`164` readings, 2018–2026) across **`863` combined days** gives a cross-device consensus view of aerobic fitness — placing both devices firmly in the **Superior** cardiovascular tier. Our **3-Wearable Sensor Calibration Audit** proved that on exact same-day overlaps (`n = 17`), Garmin and Pixel VO2 Max agree almost identically (**`r = +0.808, p = 8.6e-5, MAE = 0.19`**); the recent `52.6` vs. `48.2` spread is purely a measurement-timestamp difference (Pixel last logged Oct 6 at peak late-summer fitness; Garmin updated Dec 5 after lower autumn mileage):

| Device / Metric | Latest | All-Time Avg | 🏆 Highest Peak | Peak Date & Span |
| :--- | :---: | :---: | :---: | :--- |
| **Garmin Connect** (`daily_garmin`) | `48.2` | `48.7` | **🏆 `53.0`** | **Apr 9, 2023** (`n = 716`, 2020–2026 · last updated Dec 5, 2026) |
| **Pixel Watch / Google Health** (`daily_google`) | **`52.6`** | `49.4` | **🏆 `52.6`** | **Oct 6, 2026** (`n = 164`, 2018–2026 · climbed 50.4 → 52.6 Aug–Oct 2026) |
| **✨ Blended Consensus (Garmin + Pixel Avg)** | **🔥 `50.4`** | **`49.0`** | **🏆 `53.0` (Overall)** / **`52.6` (2026 Peak)** | **`863` combined days** · Same-day agreement **`r = +0.808, MAE = 0.19`** |

---

## 🏅 Personal Bests & Live Multi-Wearable Snapshot (`2026-12-23` Sync)

| Domain | Headline Average / Live Today | 🏆 All-Time Personal Best / Peak | Scope & Volume (`668,513` Rows) |
| :--- | :---: | :---: | :--- |
| **Live Today (Dec 23, 2026)** | **🟢 `70%` Rec · `40 bpm` RHR · `134.1 ms` HRV** | Illness Early-Warning Risk: **`26.5%` (LOW)** | Freshly synced across WHOOP, Garmin & Google Health |
| **VO2 Max (Blended)** | **`50.4`** latest · **`49.0`** avg | **🏆 `53.0`** Garmin / **`52.6`** Pixel | `863` combined VO2 days · Est. LT Pace **`8:44/mi`** |
| **WHOOP Recovery** | **`71.3%`** avg (`69.3%` 30d) | **🏆 `98%`** (Apr 27, 2025) · `61.7%` Green | `1,528` days (2022–2026) |
| **Autonomic HRV / RHR** | **`140.8 ms`** / **`40.1 bpm`** | **🏆 `175.2 ms` HRV** · **🏆 `32 bpm` RHR** (Sep 3, 2025) | Elite parasympathetic tone |
| **Sleep Architecture** | **`7.05 h`** (`100.0m` Deep + `141.5m` REM) | **`241.5 min` avg restorative sleep/night** | `1,527` nights causally modeled |
| **Endurance Volume** | `2,714` runs · `320` rides · `930` lifts | **🏆 `5,132.8` run miles** · **🏆 `26.24 mi` Marathon** | `6,295` workouts · Peak Strain **`20.1/21`** |
| **Dexcom Stelo CGM** | **`109.8 mg/dL`** · **`91.4%` TIR** | **🏆 `98.9%` TIR (70–140)** (Jun 2025) · GMI **`5.94%`** | `37,444` 5-min readings across `53` days |
| **Macroscope Nutrition** | **`2,373 kcal`** · `105g` P · `27g` Fiber | Top Meal Score **`82.8/100`** (`617` meals scored) | `4,550` entries (`226` days) linked to CGM & RHR |
| **2s Pixel HR & Journal** | `59.3 bpm` non-workout daytime HR | **`538k+`** 2-second HR samples · **`95,263`** journal logs | `196` tracked WHOOP habits across `1,123` days |

---

## 💡 What 668,513 Records & 75 Models Revealed About Me

Every single finding below was tested across multiple causal, Bayesian, ML, and deep-learning methods — including honest caveats where naive correlations or small-sample detectors were weak:

### 1. 🧠 Nervous System, Recovery, Sleep Architecture, Travel & Illness Early-Warning
- **Work stress hurts recovery *directly* — not by stealing sleep:** Across `95,263` WHOOP Journal rows, causal mediation shows **work video calls (`−4.32%` total; `−4.68%` direct autonomic)** and **WFH (`−4.36%`, `z = −4.31`, `−3.16 ms` HRV)** drag recovery almost entirely through direct sympathetic nervous-system load. Our **Deep & REM Sleep Causal Optimizer** (`n = 1,527` nights) independently confirms this: WFH and screen-in-bed actually *lengthen* sleep slightly (`+3–6 min`) yet still drop next-morning recovery.
- **Alcohol & Caffeine Damage-Control Playbook (`1,092` days):** Alcohol cuts recovery **`−4.26%`** (`p < 0.001`), raises RHR **`+0.87 bpm`**, and drops HRV **`−2.69 ms`**. The #1 mitigator: **never stack alcohol with a late meal** — alcohol *without* a late meal holds **`69.0%` Green** vs. **`55.7%`** when paired with late food (**`+13.2%` swing, `p = 0.001`**, `−1.74 bpm` RHR, **`+10.4 ms` HRV**!). Vacation (`+4.8%`) and hydration (`+3.0%`) also cushion drinking nights. Caffeine nudges running efficiency up (`+0.0213 EF`) with zero recovery loss, though it quietly raises overnight RHR (`+1.27 bpm`, `p < 0.001`).
- **Bedroom Micro-Habits Audit (`n = 401–1,109` nights):** **Your cat is innocent!** Sleeping with a cat in the bedroom associates with **`+17.3 min` more sleep**, **`+12.0 min` more REM**, and **`+2.81%` recovery** (`p = 0.061`). Stretching trends positive (`+1.65%` rec), while **social media (`+2.03 bpm` RHR, `−5.50 ms` HRV)** and **sleep noise (`+1.41 bpm` RHR)** show quiet sympathetic drags.
- **Travel, Jet Lag & Return-Home Slump (`31` flights · `126` vacation days · `7` multi-timezone trips incl. April 2024 Spain):** Controlling for year, alcohol, late meals, and strain (`n = 943`), **outbound +6h to +8h Eastbound flights** cause a sharp 48h sleep-deprivation crash (Day 0 **`28.7%`** rec, `3.3h` sleep, `−174m` Deep+REM) followed by rapid adaptation (**Day +2 `82.0%` Green**, `RHR −2.3 bpm`). **Vacation days** causally lift Recovery **`+6.0%`** (`p = 0.0004`) and HRV **`+3.7 ms`** (`p = 0.001`) (April 2024 Spain settled days averaged **~79% rec**, `37–39 bpm` RHR, and `155–164 ms` HRV). The real trap is **Return Home Days +4 to +7 (`55–63%` rec, HRV `−10 to −13 ms`)**.
- **Overnight SpO2, Breathing & Skin Temp (`25,915` Pixel readings + `1,528` WHOOP nights):** Healthy oxygenation (Pixel mean **`94.80%`**, only `0.52% <90%`; WHOOP **`96.19%`**). **Late meals** are the #1 driver of elevated overnight **Respiratory Rate (`+0.364 rpm`, `p < 0.0001`)**, followed by high strain (`+0.138 rpm`), while illness spikes **Skin Temp (`+0.142°C`, `p = 0.021`)**.
- **Sleep Architecture levers (`241.5 min` restorative/night = `100.0m` Deep + `141.5m` REM):** **High Sleep Consistency (≥80%)** is the #1 causal sleep lever (**`+7.4 min` total sleep, `+2.6 min` REM**), followed by **Strength days (`+6.6 min` total)**. **Running days causally boost REM sleep (`+3.53 min`, `z = 1.92`)** without eroding Deep sleep. Adding **+1 hr sleep** causally lifts HRV by **`+1.23 ms`** (`p = 0.009`) and running efficiency by **`+0.039`** (`p = 0.0008`).
- **Running taxes tomorrow; Strength lifts tomorrow:** Double Machine Learning (`n = 1,509` days) proves running days causally lower next-morning recovery by **`−4.10%`** (`p < 0.0001`), drop HRV **`−1.77 ms`**, and raise RHR **`+1.45 bpm`** (`P>0 = 100%`). By contrast, **Strength days trend positive (`+1.75%` recovery, `P>0 = 94%`)**.
- **Illness Early-Warning & Slump Fingerprint (`18` sick episodes · `15` RHR-surge slumps):** Same-day illness detection hits **Gradient Boosting ROC-AUC = `0.725`**. Across `15` fatigue slumps, a clear **6-day lead-in** appears (`Recovery 73.3% → 62.3%`, sleep `7.11h → 6.88h`) before the trough, requiring `7–14 days` to fully rebound.

### 2. 🏃 Aerobic Fitness, Training Zones, Biomechanics, Body Comp & Seasonality
- **Training Zones, Karvonen `%HRR` & Mileage Ladder (`1,013` runs · `800.7` hrs):** Because your elite `40 bpm` RHR widens Heart Rate Reserve, Garmin's default `%MaxHR` labels your true steady aerobic sweet spot (`148–158 bpm`, `9:35–9:49/mi`) as "Zone 3" (Power Zones rate `50.5%` Easy, and single Z3 runs cost identical next-day RHR to Z2: `+0.95` vs `+0.80 bpm`). Controlling for reverse causality, **Garmin Z3 is your #1 forward 28-day VO2 Max builder (`+0.137 VO2 pts/hr`, `p < 0.0001`)**. Across weekly mileage tiers: at **`~15 mi/wk` (`12–18`)**, pure slow Z1–Z2 under-stimulates (`VO2 46.2` vs `49.9` on Z3-centered blocks), whereas ramping to **`25+` (`VO2 50.2`, `Rec 70.4%`)**, **`30+` (`VO2 50.8`, `Rec 73.9%`, Hard Z4–Z5 drops to `9.9%`)**, **`35+` (`VO2 52.0`, `Rec 80.0%`)**, and **`40+` peak weeks (`VO2 51.5`, `Rec 76.3%`)** unlocks your highest VO2 Max when Easy Z1–Z2 + Steady Z3 make up `86–90%` of mileage.
- **Outdoor (`758`) vs. Treadmill (`241`) & Hills (`755` runs):** Treadmill runs produce **identical aerobic efficiency (`EF 1.10` vs. `1.10`)** with **higher cadence (`+2.27 spm`, `p < 0.0001`)**, **shorter GCT (`−3.9 ms`, `p = 0.001`)**, and **`−2.5 bpm` lower HR** — validating hotel treadmill runs. On outdoor hills, every **`+100 ft/mi`** elevation gain costs **`+52.3 sec/mi`** (`p < 0.0001`).
- **Body Composition Sweet Spot (`2015–2026`, latest `185.3 lb`, `13.9%` BF) & 8-Year Seasonality:** **`183–189 lb`** is your optimal performance/HRV window (peak HRV `146.0 ms` / RHR `36.7` at `186–189 lb`; peak EF `1.125` at `183–186 lb`). Peak outdoor running efficiency hits in **Spring / May (`EF 1.126`, `9:25/mi`)**; Summer slows outdoor pace **`+12.3 sec/mi`** vs. Fall while bringing your lowest RHR (`38.8 bpm`) and highest HRV (`142.6 ms`).
- **Best Time of Day to Run & Exercise (`984` Garmin runs · `1,142` WHOOP workout days, local `America/New_York` time):**
  - **In-run performance:** Speed and Aerobic Efficiency are steady from **6 AM – 8 PM** (`±2–6 sec/mi` controlled, `p > 0.30`), with **Morning (<12 PM)** winning in **summer heat** (`EF = 1.122` vs. `1.072` midday) and recent **2025–2026** runs (`9:34/mi`).
  - **Overnight recovery tax of late training:** Every **+1 hour later** raises next-morning RHR by **`+0.072 bpm/hr`** (`p = 0.0010`; **`+0.097 bpm/hr`** on run days, `p = 0.0014`) and lowers HRV by **`−0.234 ms/hr`** (`p = 0.011`). **Hard 8 PM cutoff:** Workouts at **8 PM+** hurt everything at once (`−5.40%` recovery, `+1.67 bpm` run RHR, `+16.5 sec/mi` slower pace, `−10.5 min` REM).
- **Running Race-Time & Threshold Predictor (`1,009` qualifying Garmin runs, `5,106.5` mi):**
  - **Estimated Lactate Threshold Pace:** **`8:44/mi`**.
  - **Daniels VDOT Potential (Blended VO2 `50.4`):** **5K `19:48`** (`6:22/mi`) · **10K `41:03`** · **Half `1:30:53`** · **Marathon `3:09:23`** (climbing to **5K `18:58` / Half `1:27:01` / Marathon `3:01:31`** at Peak VO2 `53.0`).
- **Long aerobic memory (`8.2`-week half-life) & Cycling Cross-Training:** Bayesian Non-Negative MMM (`n = 266` weeks) finds **Running** has an `8.2`-week carryover half-life (`α = 0.92`) and **Walking** `3.6` weeks (`3.70h` Running + `2.30h` Walking for pure VO2 Max). Cycling beat the no-cycling counterfactual by **`+3.4%` EF** (`p = 0.038`), boosted cadence **`+1.69 spm`**, and ranked **#1** for preserving fitness during running breaks (`+0.0103 EF` per h/wk, `p = 0.031`).

### 3. 🩸 Optimal Meal Playbook, Glycemic Sensitivity & Non-Invasive Glucose AI
- **Personal Optimal Meal Playbook (`617` Macroscope meals scored; mean `52.6`, top decile `≥68.8`):**
  - 🍳 **#1 Breakfast (`78.5`):** Chobani protein yogurt + berries (`335 kcal`, `28g` P, `7g` fiber, `350 mg` Na)
  - 🥗 **#1 Lunch (`82.8`):** Seasoned home-cooked chicken bowl (`495 kcal`, `44g` P, `11g` fiber) · #2 Pan-seared salmon (`80.4`, `38g` P, `320 mg` Na)
  - 🐟 **#1 Dinner (`80.0`):** Seared salmon + complex carbs (`495 kcal`, `34g` P, `7g` fiber, `490 mg` Na)
  - 🥤 **#1 Snack (`82.6`):** Chocolate protein shake (`150 kcal`, `25g` P, `250 mg` Na — **only `+4.7 mg/dL` CGM spike**)
- **Top personal glucose spikers (controlling for carbs, starting BG & time):** **Rice & Noodles / Pasta** (`+52.8 mg/dL` mean peak rise, **`+18.2 mg/dL` excess** above carb-matched expectation — e.g., Chicken Pancit Bihon `+80 mg/dL`) and **Liquid Sugar / Juice** (`+43.7 mg/dL`, `+8.8` excess). Runs rapidly clear glucose (`−7 to −43 mg/dL`, clearance rate `1.60 mg/dL/min`).
- **Dinner sodium & meal size beat the 8 PM clock:** High sodium (`>3g`) causally raises next-morning RHR by **`+0.63 bpm`** (`P>0 = 98.7%`). Across 136 Macroscope days, **dinner sodium (`+0.41 bpm` RHR, `−1.41 ms` HRV/SD)** and **total calories (`+0.46 bpm` RHR)** outweigh meal clock-time alone — while severe under-fueling slightly shortens sleep (`kcal r = +0.20, p = 0.0065`).
- **Non-invasive wearable glucose AI (with honest nuance):** Daily Pixel RHR tracks 24h mean glucose at **`r = +0.886` (`p = 2.85e-17`)** across eras (daily LOOCV **`R² = 0.873, MAE = 4.21 mg/dL`**; within-era daily `r = +0.11–0.13`). Intraday, **15-min lagged 2-second HR** tracks 5-min rises (`r = +0.498, p = 2e-8`), achieving **`MAE = 12.25 mg/dL`** with meal logs and **`7.8 mg/dL`** after a 1-point calibration.

### 4. ⌚ 3-Wearable Sensor Calibration Audit (WHOOP vs. Garmin vs. Pixel Watch)
- **VO2 Max (Garmin vs. Pixel, `n = 17` exact same days):** **`r = +0.808` (`p = 8.6e-5`), bias `+0.05`, `MAE = 0.19`** — both watches agree remarkably well when measured on the same day.
- **Resting Heart Rate (WHOOP vs. Pixel, `n = 1,125` days):** **`r = 0.634`**, WHOOP reads **`−1.88 bpm`** lower (`39.7` vs. `41.6 bpm`).
- **HRV (WHOOP vs. Pixel, `n = 458` days):** WHOOP reads **`+10.34 ms`** higher (`140.9` vs. `130.6 ms`).
- **Daily Steps (Garmin vs. Pixel, `n = 35` days):** **`r = 0.924`**, Pixel captures **`+3,072`** more steps/day due to 24/7 wrist wear.

### 5. 🤖 Hidden Regimes, AI Coach & 90-Day Digital Twin Simulations
- **4 Hidden Physiological States (Gaussian HMM):** Cleanly separates **Peak Fitness** (310d: RHR 38.5, HRV 148, Rec 82.5%), **Solid Base** (504d: RHR 38.9, HRV 147, Rec 81.7% at 13.8 strain), and **High-Load / Yellow** (575d: RHR 41.1, HRV 135, Rec 61.5%). During Peak Fitness (Aug–Sep 2026), `Recovery↔HRV` tightens to **`+0.92`**, and NOTEARS causal discovery independently rediscovers `HRV → Recovery (+0.692)` and `HRV → RHR (−0.466)` from raw data.
- **Offline RL & 90-Day Digital Twin (200 Agents):** **FQI RL** lifts multi-day health value **+16%** (`1.96 → 2.27`), and **Safe CMDP** reserves Hard (`14.5+`) days for Green readiness while recommending Rest or Moderate/Lift (`8–12`) on Yellow/Red mornings. In the 90-day ABM twin, *Bike + Strength* maximizes Green days (**`69.9%`** vs. `52.1%` baseline) and *Alternating Pro* wins the overall composite (**`48.9` VO2, `170 lbs`, `59.7%` Green, `0` Red days**).
- **Predictable vs. noisy targets:** **14-day VO2 Max (`R² = 0.702`, Conformal ±1.12 pts)** and **next-day RHR spikes ≥2 bpm (`RNN/GRU ROC-AUC = 0.807`)** are strongly predictable; raw next-day recovery % has high biological noise (`MAE ≈ 12.6%`), making RHR-spike alerts and causal levers far more actionable.

---

## 🖼️ Visual Showcase

<table>
  <tr>
    <td width="50%" align="center">
      <a href="https://geoffkip.github.io/fitness_lab/causal_inference.html#run_journal_causal"><img src="reports/figures/causal/run_journal_causal__whoop_journal_causal_ate.png" alt="WHOOP Journal Causal AIPW ATE"></a>
      <br><sub><b>Causal Inference:</b> Naive vs. AIPW Causal Habit Effects (95k Journal Rows)</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://geoffkip.github.io/fitness_lab/health_mmm.html#run_bayesian_mmm_comparison"><img src="reports/figures/mmm/run_bayesian_mmm_comparison__bayesian_mmm_comparison.png" alt="Bayesian MMM vs Ridge MMM"></a>
      <br><sub><b>Health MMM:</b> Bayesian Non-Negative Saturation & 6 hr/wk Training Optimizer</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="https://geoffkip.github.io/fitness_lab/physiology_nutrition.html#run_sensor_calibration_audit"><img src="reports/figures/physiology/run_sensor_calibration_audit__sensor_calibration_audit.png" alt="3-Wearable Sensor Calibration Audit"></a>
      <br><sub><b>Sensor Calibration:</b> WHOOP vs. Garmin vs. Pixel Bland-Altman (Same-Day VO2 r = +0.808)</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://geoffkip.github.io/fitness_lab/physiology_nutrition.html#run_optimal_meal_playbook"><img src="reports/figures/physiology/run_optimal_meal_playbook__optimal_meal_playbook.png" alt="Personal Optimal Meal Playbook"></a>
      <br><sub><b>Meal Playbook:</b> 617 Macroscope Meals Scored on Protein, Fiber, Sodium, CGM & Recovery</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="https://geoffkip.github.io/fitness_lab/glucose_cgm.html#plot_daily_pixel_vs_glucose"><img src="reports/figures/glucose/plot_daily_pixel_vs_glucose__pixel_only_daily_glucose.png" alt="Pixel Watch vs Stelo CGM LOOCV"></a>
      <br><sub><b>Glycemic AI:</b> Non-Invasive Pixel Watch Daily Glucose LOOCV (R² = 0.873, MAE 4.21)</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://geoffkip.github.io/fitness_lab/ml_modeling.html#run_illness_early_warning"><img src="reports/figures/modeling/run_illness_early_warning__illness_early_warning.png" alt="Illness Early-Warning System"></a>
      <br><sub><b>Illness Early-Warning:</b> Biomarker Onset Cascade & Live Risk Gauge (Same-Day AUC 0.725)</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="https://geoffkip.github.io/fitness_lab/physiology_nutrition.html#run_workout_timing_optimizer"><img src="reports/figures/physiology/run_workout_timing_optimizer__workout_timing_optimizer.png" alt="Circadian Workout Timing Optimizer"></a>
      <br><sub><b>Workout Timing Optimizer:</b> Morning vs. Afternoon/Night Efficiency & Overnight RHR Tax</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://geoffkip.github.io/fitness_lab/physiology_nutrition.html#run_race_time_predictor"><img src="reports/figures/physiology/run_race_time_predictor__race_time_and_threshold.png" alt="Running Race-Time & Threshold Predictor"></a>
      <br><sub><b>Race-Time Predictor:</b> Aerobic Efficiency, LT Pace (8:44/mi) & VDOT 5K–Marathon Potential</sub>
    </td>
  </tr>
</table>

---

## 📊 Interactive Web Site, What-If Simulator, Guide & Executed Notebooks

All **75 registered analysis modules** (**100% passing**, **114 visual charts**) are published live via GitHub Pages with **instant search/filtering**, **click-to-zoom chart lightboxes**, and structured 4-part plain-English guides (**Question · Data Used · How the Model Works · What the Results Mean**):

| Resource | Live Web | Repo Source | Description |
| :--- | :---: | :---: | :--- |
| **🎯 Today's Daily Cockpit** | [Open Live](https://geoffkip.github.io/fitness_lab/cockpit.html) | [`reports/cockpit.html`](reports/cockpit.html) | Unified 5-tab Morning / Body Battery & HR / Load & Form / Historic Trends / Evening view with interactive simulators + Spain Travel Mode |
| **📊 Executive Dashboard** | [Open Live](https://geoffkip.github.io/fitness_lab/) | [`reports/index.html`](reports/index.html) | Live KPIs, 6-card Executive Protocol, domain hub, and searchable 75-module registry |
| **📖 Plain-English Guide** | [Open Live](https://geoffkip.github.io/fitness_lab/guide.html) | [`reports/GUIDE.md`](reports/GUIDE.md) | Jargon-free guide to every wearable source and all 19 causal, MMM, CGM, RL, and ML methods/metrics |
| **📝 Master Findings Summary** | — | [`reports/SUMMARY.md`](reports/SUMMARY.md) | GitHub-native synthesis of actionable takeaways, live KPIs, and plain-English findings for all 75 modules |

### Domain Reports & Executed Jupyter Notebooks

| Domain | Live HTML Report | Markdown Report | Executed Jupyter Notebook | Passed | Charts |
| :--- | :--- | :--- | :--- | :---: | :---: |
| ⚗️ **Causal Inference & Counterfactuals** | [`causal_inference.html`](https://geoffkip.github.io/fitness_lab/causal_inference.html) | [`causal_inference.md`](reports/causal_inference.md) | [`02_causal_inference_and_recovery.ipynb`](notebooks/02_causal_inference_and_recovery.ipynb) | 16 / 16 | 21 |
| 📈 **Health Marketing Mix Modeling (MMM)** | [`health_mmm.html`](https://geoffkip.github.io/fitness_lab/health_mmm.html) | [`health_mmm.md`](reports/health_mmm.md) | [`04_health_mmm_and_habit_optimization.ipynb`](notebooks/04_health_mmm_and_habit_optimization.ipynb) | 3 / 3 | 3 |
| 🩸 **Dexcom Stelo CGM & Glycemic AI** | [`glucose_cgm.html`](https://geoffkip.github.io/fitness_lab/glucose_cgm.html) | [`glucose_cgm.md`](reports/glucose_cgm.md) | [`03_glucose_cgm_and_glycemic_ai.ipynb`](notebooks/03_glucose_cgm_and_glycemic_ai.ipynb) | 24 / 24 | 27 |
| ❤️ **Physiology, High-Res HR & Nutrition** | [`physiology_nutrition.html`](https://geoffkip.github.io/fitness_lab/physiology_nutrition.html) | [`physiology_nutrition.md`](reports/physiology_nutrition.md) | [`01_data_overview_and_physiology.ipynb`](notebooks/01_data_overview_and_physiology.ipynb) | 13 / 13 | 15 |
| 🧠 **Predictive ML, SHAP, RL, DL & Graph AI** | [`ml_modeling.html`](https://geoffkip.github.io/fitness_lab/ml_modeling.html) | [`ml_modeling.md`](reports/ml_modeling.md) | [`05_ml_shap_and_predictive_modeling.ipynb`](notebooks/05_ml_shap_and_predictive_modeling.ipynb) | 18 / 18 | 45 |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph Sources["Wearables & APIs"]
        W["WHOOP v2 + Journal"]
        G["Garmin Personal API"]
        GH["Google Health v4 / Pixel 2s HR"]
        CGM["Dexcom Stelo CGM"]
        M["Macroscope Nutrition"]
    end

    subgraph Storage["Local Warehouse (Gitignored)"]
        DB[("SQLite health.db\n668,513 rows · 10 tables\n(or synthetic demo-db)")]
    end

    subgraph Core["src/fitness_health/ (75 Modules)"]
        C1["ingestion/ (10)\nSync · Pipeline · DemoDB"]
        C2["causal/ (16)\nDML · Travel · Alcohol · Bedroom"]
        C3["mmm/ (3)\nBayesian & Ridge MMM"]
        C4["glucose/ (24)\nCGM · 2s HR · GlucoFM"]
        C5["physiology/ (13)\nZones · BodyComp · Treadmill · SpO2"]
        C6["modeling/ (18)\nIllness · Seasonality · RL · GenAI"]
    end

    subgraph Outputs["Reports, Daily Cockpit & CI/CD"]
        OS["outputs/manifest.json\nJSON-Aware Highlights"]
        REP["reports/cockpit.html & *.html\n114 Charts · Live GitHub Pages"]
        NB["notebooks/01..05*.ipynb\nExecuted with Inline Charts"]
    end

    Sources --> C1 --> DB
    DB --> C2 & C3 & C4 & C5 & C6
    C2 & C3 & C4 & C5 & C6 --> OS
    OS --> REP & NB
```

<details>
<summary><b>📁 Click to expand complete repository layout</b></summary>

```text
fitness_lab/
├── .github/workflows/
│   ├── ci.yml                       # GitHub Actions CI: ruff lint, pytest, and synthetic demo-db smoke test
│   └── pages.yml                    # Auto-deploys reports/ (Daily Cockpit, Dashboard, Guide, 114 charts) to GitHub Pages
├── pyproject.toml                   # PEP 621 package metadata, optional extras, CLI entrypoint, ruff & pytest config
├── Makefile                         # Repeatable targets: install, sync, pipeline, demo-db, run-core, run-all, report, notebooks, test, lint
├── README.md                        # Project showcase & documentation (this file)
├── src/
│   └── fitness_health/
│       ├── config.py                # Centralized Settings & env-overridable path resolution (zero hardcoded paths)
│       ├── db.py                    # Shared SQLite context manager & schema/date-span metadata inspector
│       ├── output_store.py          # Thread-safe OutputStore managing outputs/manifest.json, JSON-aware highlights & logs
│       ├── cli.py                   # Unified `fitness-health` CLI (info, list, sync, pipeline, demo-db, run, report, notebooks, brief)
│       ├── ingestion/               # DB init, WHOOP/Garmin/Google Health sync, daily_pipeline, synthetic demo_db, backfill (10)
│       ├── causal/                  # RDD, DiD, Synthetic Control, CausalImpact, DML/AIPW, Uplift, Cox, Sleep, Travel, Bedroom, Alcohol (16)
│       ├── mmm/                     # Ridge + Hill MMM, Bayesian HalfNormal MAP MMM, PyMC-Marketing MCMC (3)
│       ├── glucose/                 # Dexcom Stelo CGM, diet sensitivity, SHAP, GlucoFM & 2s HR glucose AI (24)
│       ├── physiology/              # 2s HR, HRR, Nutrition, Meals, Race, Calib, Timing, BodyComp, Zones, Treadmill/Hills, SpO2 (13)
│       ├── modeling/                # Illness Early-Warning, Seasonality/Slump, XGBoost/SHAP, Offline RL, RNN/LSTM, GNN, ABM, HMM, GenAI (18)
│       └── reporting/               # cockpit_builder.py, explanations.py (75/75), daily_brief.py, runner.py, report_generator.py, notebook_builder.py
├── outputs/
│   ├── manifest.json                # Master machine-readable registry of every analysis run
│   ├── summary/kpis_and_findings.json
│   └── runs/<domain>/<module>/      # Structured metadata.json & stdout.txt per executed module
├── reports/
│   ├── cockpit.html                 # Unified 5-tab Morning / Body Battery & HR / Load & Form / Historic Trends / Evening Cockpit
│   ├── index.html & SUMMARY.md      # Searchable Executive Dashboard & Master Markdown Summary
│   ├── guide.html & GUIDE.md        # Searchable Plain-English Data, Methods & Metrics Guide
│   ├── <domain>.html & <domain>.md  # Per-domain interactive HTML (filter + chart lightbox) & Markdown reports
│   ├── notebooks/*.html             # Rendered HTML versions of all 5 executed Jupyter notebooks
│   └── figures/<domain>/*.png       # 114 canonical generated charts
├── notebooks/                       # 5 executed Jupyter notebooks with inline tables & embedded charts
└── tests/                           # Pytest suite (config, DB, demo-db, OutputStore, cockpit, 75/75 explanations, syntax & CLI)
```

</details>

---

## ⚡ Quickstart

### Try It Instantly (No Private Data Needed)
Anyone can clone `fitness_lab` and generate a realistic 180-day synthetic wearable database to run analyses and reports locally:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Generate a synthetic multi-wearable SQLite database matching health.db's schema
.venv/bin/fitness-health demo-db --out /tmp/demo_health.db --days 180
HEALTH_DB_PATH=/tmp/demo_health.db .venv/bin/fitness-health info
HEALTH_DB_PATH=/tmp/demo_health.db .venv/bin/fitness-health report
```

### Full Personal Pipeline (Live Wearables + Daily Automation)

```bash
# 1. Install full ML/Bayesian/Notebook stack
uv pip install --python .venv/bin/python -e ".[deep,bayesian,frontier,notebooks,dev]"

# 2. One-command daily pipeline: sync APIs -> refresh daily brief & illness risk -> rebuild reports (+ optional Drive DB backup)
.venv/bin/fitness-health pipeline --days 5
# Or with automatic Google Drive backup of health.db:
.venv/bin/fitness-health pipeline --days 5 --backup-drive

# 3. Run all or core analyses & regenerate reports + simulator + executed notebooks
.venv/bin/fitness-health run --core --workers 2
.venv/bin/fitness-health report
.venv/bin/fitness-health notebooks

# 4. Test & lint
make test   # pytest
make lint   # ruff check
```

<details>
<summary><b>⚙️ Click to expand environment variables & OAuth configuration</b></summary>

All paths and credentials are resolved centrally in [`src/fitness_health/config.py`](src/fitness_health/config.py):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `HEALTH_DB_PATH` | `<repo>/health.db` | Path to SQLite multi-wearable warehouse |
| `HEALTH_TOKEN_DIR` | `~/.health_tokens` | Local OAuth token & email config directory (gitignored) |
| `HEALTH_OUTPUT_DIR` | `<repo>/outputs` | Structured `manifest.json` and per-run metadata/logs |
| `HEALTH_REPORTS_DIR` | `<repo>/reports` | Generated HTML/Markdown reports, simulator & canonical figures |
| `HEALTH_NOTEBOOKS_DIR` | `<repo>/notebooks` | Generated & executed Jupyter notebooks |
| `HEALTH_SYNC_TZ` | `America/New_York` | Local timezone for daily rollups and briefs |
| `WHOOP_CLIENT_ID`, `WHOOP_CLIENT_SECRET_RAW` | — | WHOOP OAuth2 credentials (`http://localhost:3000/callback`) |
| `GARMIN_PERSONAL_API_KEY_RAW` | — | Garmin Official Personal API key |
| `GOOGLE_HEALTH_CLIENT_ID`, `GOOGLE_HEALTH_CLIENT_SECRET` | — | Google Health v4 OAuth2 PKCE credentials |

</details>
