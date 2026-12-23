# 📖 Plain-English Data, Methods & Metrics Guide

> **Updated:** `2026-12-23 14:45 UTC` | **Interactive HTML Version:** [`guide.html`](guide.html) | **What-If Simulator:** [`simulator.html`](simulator.html) | **Executive Dashboard:** [`index.html`](index.html)

No econometrics or machine-learning background required. This guide explains every wearable data source in `health.db` and translates every statistical, causal, CGM, MMM, and AI concept used across our 66 analysis modules.

## 1. Wearable & Health Data Sources

### WHOOP (daily_whoop & whoop_journal)
- **Coverage:** 1,527 daily summaries (2022–2026) · 95,263 journal responses across 196 habits
- **What it measures:** Overnight recovery score (0–100%, Green ≥67%, Yellow 34–66%, Red <34%), Heart Rate Variability (HRV RMSSD in ms), Resting Heart Rate (RHR in bpm), sleep stages (REM, Deep, Light, Awake), daily cardiovascular strain (0–21), and daily yes/no habit logs.
- **Why it matters:** Primary autonomic readiness and lifestyle outcome dataset — used across causal inference, survival, HMM, RL, and SHAP models.

### Garmin Connect (daily_garmin & activities)
- **Coverage:** 1,484 daily summaries (2020–2026) · 6,295 workout sessions (2,714 runs, 320 rides, 930 strength)
- **What it measures:** Estimated VO2 Max (aerobic ceiling), GPS running distance, pace (min/mi), cadence (steps/min), power, elevation, heart rate, and Body Battery/stress.
- **Why it matters:** Provides long-horizon aerobic fitness (VO2 Max) and exact workout mechanics needed for Health MMM, cycling cross-training counterfactuals, and pace modeling.

### Google Health / Pixel Watch (daily_google & pixel_hr_2s)
- **Coverage:** 1,793 daily records (2018–2026) · 463,294 2-second HR samples (Dec 2026)
- **What it measures:** Daily steps, Pixel RHR/HRV/respiratory rate, sleep skin temperature, weight/body-fat scale readings, and ultra-high-resolution ~2-second wrist heart rate.
- **Why it matters:** The 2-second heart-rate stream captures subtle daytime autonomic stress spikes, post-run heart-rate recovery kinetics, and non-invasive blood glucose signals.

### Dexcom Stelo CGM (google_data_points: blood-glucose)
- **Coverage:** 37,444 five-minute glucose readings across 53 days (2025–2026)
- **What it measures:** Interstitial blood glucose (mg/dL) every 5 minutes around the clock, capturing overnight fasting baselines, post-meal spikes, and exercise glucose drops.
- **Why it matters:** Enables clinical glycemic profiling (Mean, TIR 70–140, GMI, CV%), personal food-sensitivity rankings, and training non-invasive wearable glucose predictors.

### Macroscope & Google Health Nutrition (nutrition_logs)
- **Coverage:** 4,547 meal entries across 225 days (133 clean Macroscope days averaging 2,373 kcal, 105g protein, 27g fiber)
- **What it measures:** Timestamped meal descriptions, calories, protein, carbs, fat, fiber, sugar, sodium, and late-eating flags (meals logged after 8:00 PM).
- **Why it matters:** Links exact foods and meal timing directly to post-meal CGM spikes, overnight RHR/HRV shifts, and semantic meal retrieval (RAG).

## 2. Plain-English Methods & Metrics Glossary

| Method / Metric | Category | What It Means in Plain English |
| :--- | :--- | :--- |
| **ATE & CATE (Average / Conditional Average Treatment Effect)** | `Causal Inference` | ATE is the average cause-and-effect change from doing a habit (e.g., running today causes −4.1% recovery tomorrow, on average). CATE asks whether that effect is bigger or smaller for specific conditions (e.g., when already fatigued vs. well-rested). |
| **Double Machine Learning (DML) & AIPW** | `Causal Inference` | Instead of raw correlation (which gets fooled because you run more when you already feel great), DML/AIPW uses ML models to strip out baseline health, sleep, strain, and calendar effects from BOTH the habit and the outcome — isolating the true causal effect. |
| **Regression Discontinuity Design (RDD)** | `Causal Inference` | Compares days sitting just barely above vs. just barely below an arbitrary cutoff (like WHOOP's 67% Green threshold: 67% vs. 66%). Because those days are physiologically almost identical, any sudden jump at 67% isolates the pure psychological/behavioral effect of seeing a Green badge. |
| **Difference-in-Differences (DiD), Synthetic Control & CausalImpact** | `Causal Inference` | Quasi-experimental methods that build a 'what-would-have-happened' counterfactual trajectory (using pre-period trends or similar control periods) to measure the real impact of a regime shift, such as ramping up indoor cycling or changing work routines. |
| **Causal Uplift (T/X/R-Learner & Qini Score)** | `Causal Inference` | Estimates WHICH specific days gain the most from an intervention (like getting ≥7h sleep). A positive Qini score means targeting the top-ranked days produces more Green recoveries than random targeting. |
| **Cox Proportional Hazards Survival Model** | `Causal Inference` | Models 'time until an event happens' — here, how many consecutive Green recovery days last before a Yellow/Red drop occurs. A hazard ratio (exp(coef)) > 1.0 means a factor increases the daily risk of breaking a Green streak. |
| **Health MMM: Geometric Adstock & Hill Saturation** | `Marketing Mix Modeling` | Borrowed from advertising analytics: Adstock captures fitness carryover (a run today still helps your VO2 Max weeks later, decaying with half-life α), while Hill saturation captures diminishing returns (going from 0→2 hrs/wk helps much more than 6→8 hrs/wk). |
| **Bayesian Non-Negative MAP & NUTS MCMC** | `Marketing Mix Modeling` | Unconstrained regression can assign nonsensical negative weights to correlated workouts. Bayesian HalfNormal priors enforce that training volume has non-negative aerobic contribution and produce full uncertainty intervals (credible intervals) via MCMC sampling. |
| **CGM Metrics: Mean, TIR, GMI, CV%, iAUC** | `Glucose & CGM` | TIR (Time in Range 70–140 mg/dL) is the % of time in an optimal non-diabetic glucose band; GMI estimates equivalent HbA1c from mean glucose; CV% measures glucose swings (<20% is very stable); iAUC measures total spike area above pre-meal baseline after eating. |
| **TimeSeriesSplit, LOOCV & Zero-Leakage Evaluation** | `Machine Learning` | Strict ways of testing predictions honestly: TimeSeriesSplit always trains on the past and tests on the future; Leave-One-Day-Out (LODO/LOOCV) hides an entire day of glucose readings during training so the model cannot 'cheat' by memorizing nearby minutes from the same day. |
| **R², MAE, RMSE, Pearson r & Spearman ρ** | `Evaluation Metrics` | MAE is the average absolute prediction error in real units (e.g., mg/dL or % recovery). R² measures how much variance the model explains (1.0 = perfect, 0.0 = no better than guessing the average, negative = noisier than guessing the average). r and ρ measure linear and rank correlation (−1 to +1). |
| **SHAP (SHapley Additive exPlanations)** | `Explainable AI` | Breaks down every individual ML prediction into exact feature contributions (e.g., '+3.2% recovery from low RHR, −2.1% from high yesterday strain'), making black-box tree models transparent. |
| **Offline Reinforcement Learning (FQI, CQL, Safe CMDP)** | `Decision Optimization` | Learns an optimal daily workout intensity policy purely from historical data without unsafe trial-and-error. Conservative Q-Learning (CQL) avoids overestimating rarely tried actions, and Safe CMDP enforces a risk budget against Red recovery days. |
| **Gaussian Process (GP) & Conformal Prediction** | `Uncertainty Quantification` | Instead of a single point guess, GPs model smooth curves with uncertainty bands, and Conformal Prediction constructs mathematically calibrated 90% prediction intervals that guarantee the true value falls inside the band ~90% of the time. |
| **Gaussian Hidden Markov Model (HMM)** | `Latent State Modeling` | Automatically discovers hidden multi-day physiological states (like 'Peak Fitness', 'Solid Base', 'High-Load / Fatigued') from daily RHR, HRV, recovery, and strain, and estimates the probability of transitioning between states. |
| **Dynamic Graphs, Graphical Lasso & NOTEARS Causal DAG** | `Network & Causal Discovery` | Treats biometrics as a connected network. Graphical Lasso separates direct physiological links from indirect echoes, while NOTEARS searches for a directed cause-and-effect flowchart (DAG) directly from daily time-series data. |
| **RNN, GRU, LSTM, TCN & Neural ODE** | `Sequence Deep Learning` | Neural networks built for multi-day sequences. They read sliding windows of past days (e.g., 7–14 days of strain, sleep, RHR, HRV) to detect upcoming fatigue or RHR spikes, with Neural ODEs modeling continuous smooth physiological drift. |
| **Agent-Based Modeling (ABM Digital Twin)** | `Simulation` | Simulates 200 virtual copies of your physiology over 90 days using parameters calibrated to your own health.db, letting you safely test alternative training and nutrition strategies before trying them in real life. |
| **Generative AI (TimeGAN, Diffusion, VAE) & Semantic RAG** | `Generative & Retrieval AI` | TimeGAN and Conditional Diffusion generate realistic synthetic health trajectories and probabilistic 5-day forecasts; Semantic RAG embeds your meal descriptions so you can search your food history by plain-English intent (e.g., 'high protein homemade dinner low sodium'). |
