"""Plain-English explanations of all 61 analysis modules, data sources, and statistical/ML methods."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModuleExplanation:
    question: str
    data: str
    method: str
    interpretation: str


DATA_SOURCES_GUIDE: list[dict[str, str]] = [
    {
        "source": "WHOOP (daily_whoop & whoop_journal)",
        "coverage": "1,527 daily summaries (2022–2026) · 95,263 journal responses across 196 habits",
        "what_it_measures": (
            "Overnight recovery score (0–100%, Green ≥67%, Yellow 34–66%, Red <34%), Heart Rate Variability (HRV RMSSD in ms), "
            "Resting Heart Rate (RHR in bpm), sleep stages (REM, Deep, Light, Awake), daily cardiovascular strain (0–21), and daily yes/no habit logs."
        ),
        "why_it_matters": (
            "Primary autonomic readiness and lifestyle outcome dataset — used across causal inference, survival, HMM, RL, and SHAP models."
        ),
    },
    {
        "source": "Garmin Connect (daily_garmin & activities)",
        "coverage": "1,484 daily summaries (2020–2026) · 6,295 workout sessions (2,714 runs, 320 rides, 930 strength)",
        "what_it_measures": (
            "Estimated VO2 Max (aerobic ceiling), GPS running distance, pace (min/mi), cadence (steps/min), power, elevation, heart rate, and Body Battery/stress."
        ),
        "why_it_matters": (
            "Provides long-horizon aerobic fitness (VO2 Max) and exact workout mechanics needed for Health MMM, cycling cross-training counterfactuals, and pace modeling."
        ),
    },
    {
        "source": "Google Health / Pixel Watch (daily_google & pixel_hr_2s)",
        "coverage": "1,793 daily records (2018–2026) · 463,294 2-second HR samples (Dec 2026)",
        "what_it_measures": (
            "Daily steps, Pixel RHR/HRV/respiratory rate, sleep skin temperature, weight/body-fat scale readings, and ultra-high-resolution ~2-second wrist heart rate."
        ),
        "why_it_matters": (
            "The 2-second heart-rate stream captures subtle daytime autonomic stress spikes, post-run heart-rate recovery kinetics, and non-invasive blood glucose signals."
        ),
    },
    {
        "source": "Dexcom Stelo CGM (google_data_points: blood-glucose)",
        "coverage": "37,444 five-minute glucose readings across 53 days (2025–2026)",
        "what_it_measures": (
            "Interstitial blood glucose (mg/dL) every 5 minutes around the clock, capturing overnight fasting baselines, post-meal spikes, and exercise glucose drops."
        ),
        "why_it_matters": (
            "Enables clinical glycemic profiling (Mean, TIR 70–140, GMI, CV%), personal food-sensitivity rankings, and training non-invasive wearable glucose predictors."
        ),
    },
    {
        "source": "Macroscope & Google Health Nutrition (nutrition_logs)",
        "coverage": "4,547 meal entries across 225 days (133 clean Macroscope days averaging 2,373 kcal, 105g protein, 27g fiber)",
        "what_it_measures": (
            "Timestamped meal descriptions, calories, protein, carbs, fat, fiber, sugar, sodium, and late-eating flags (meals logged after 8:00 PM)."
        ),
        "why_it_matters": (
            "Links exact foods and meal timing directly to post-meal CGM spikes, overnight RHR/HRV shifts, and semantic meal retrieval (RAG)."
        ),
    },
]

METHODS_GLOSSARY: list[dict[str, str]] = [
    {
        "term": "ATE & CATE (Average / Conditional Average Treatment Effect)",
        "category": "Causal Inference",
        "plain_english": (
            "ATE is the average cause-and-effect change from doing a habit (e.g., running today causes −4.1% recovery tomorrow, on average). "
            "CATE asks whether that effect is bigger or smaller for specific conditions (e.g., when already fatigued vs. well-rested)."
        ),
    },
    {
        "term": "Double Machine Learning (DML) & AIPW",
        "category": "Causal Inference",
        "plain_english": (
            "Instead of raw correlation (which gets fooled because you run more when you already feel great), DML/AIPW uses ML models to strip out "
            "baseline health, sleep, strain, and calendar effects from BOTH the habit and the outcome — isolating the true causal effect."
        ),
    },
    {
        "term": "Regression Discontinuity Design (RDD)",
        "category": "Causal Inference",
        "plain_english": (
            "Compares days sitting just barely above vs. just barely below an arbitrary cutoff (like WHOOP's 67% Green threshold: 67% vs. 66%). "
            "Because those days are physiologically almost identical, any sudden jump at 67% isolates the pure psychological/behavioral effect of seeing a Green badge."
        ),
    },
    {
        "term": "Difference-in-Differences (DiD), Synthetic Control & CausalImpact",
        "category": "Causal Inference",
        "plain_english": (
            "Quasi-experimental methods that build a 'what-would-have-happened' counterfactual trajectory (using pre-period trends or similar control periods) "
            "to measure the real impact of a regime shift, such as ramping up indoor cycling or changing work routines."
        ),
    },
    {
        "term": "Causal Uplift (T/X/R-Learner & Qini Score)",
        "category": "Causal Inference",
        "plain_english": (
            "Estimates WHICH specific days gain the most from an intervention (like getting ≥7h sleep). A positive Qini score means targeting the top-ranked "
            "days produces more Green recoveries than random targeting."
        ),
    },
    {
        "term": "Cox Proportional Hazards Survival Model",
        "category": "Causal Inference",
        "plain_english": (
            "Models 'time until an event happens' — here, how many consecutive Green recovery days last before a Yellow/Red drop occurs. "
            "A hazard ratio (exp(coef)) > 1.0 means a factor increases the daily risk of breaking a Green streak."
        ),
    },
    {
        "term": "Health MMM: Geometric Adstock & Hill Saturation",
        "category": "Marketing Mix Modeling",
        "plain_english": (
            "Borrowed from advertising analytics: Adstock captures fitness carryover (a run today still helps your VO2 Max weeks later, decaying with half-life α), "
            "while Hill saturation captures diminishing returns (going from 0→2 hrs/wk helps much more than 6→8 hrs/wk)."
        ),
    },
    {
        "term": "Bayesian Non-Negative MAP & NUTS MCMC",
        "category": "Marketing Mix Modeling",
        "plain_english": (
            "Unconstrained regression can assign nonsensical negative weights to correlated workouts. Bayesian HalfNormal priors enforce that training volume "
            "has non-negative aerobic contribution and produce full uncertainty intervals (credible intervals) via MCMC sampling."
        ),
    },
    {
        "term": "CGM Metrics: Mean, TIR, GMI, CV%, iAUC",
        "category": "Glucose & CGM",
        "plain_english": (
            "TIR (Time in Range 70–140 mg/dL) is the % of time in an optimal non-diabetic glucose band; GMI estimates equivalent HbA1c from mean glucose; "
            "CV% measures glucose swings (<20% is very stable); iAUC measures total spike area above pre-meal baseline after eating."
        ),
    },
    {
        "term": "TimeSeriesSplit, LOOCV & Zero-Leakage Evaluation",
        "category": "Machine Learning",
        "plain_english": (
            "Strict ways of testing predictions honestly: TimeSeriesSplit always trains on the past and tests on the future; Leave-One-Day-Out (LODO/LOOCV) "
            "hides an entire day of glucose readings during training so the model cannot 'cheat' by memorizing nearby minutes from the same day."
        ),
    },
    {
        "term": "R², MAE, RMSE, Pearson r & Spearman ρ",
        "category": "Evaluation Metrics",
        "plain_english": (
            "MAE is the average absolute prediction error in real units (e.g., mg/dL or % recovery). R² measures how much variance the model explains "
            "(1.0 = perfect, 0.0 = no better than guessing the average, negative = noisier than guessing the average). r and ρ measure linear and rank correlation (−1 to +1)."
        ),
    },
    {
        "term": "SHAP (SHapley Additive exPlanations)",
        "category": "Explainable AI",
        "plain_english": (
            "Breaks down every individual ML prediction into exact feature contributions (e.g., '+3.2% recovery from low RHR, −2.1% from high yesterday strain'), "
            "making black-box tree models transparent."
        ),
    },
    {
        "term": "Offline Reinforcement Learning (FQI, CQL, Safe CMDP)",
        "category": "Decision Optimization",
        "plain_english": (
            "Learns an optimal daily workout intensity policy purely from historical data without unsafe trial-and-error. Conservative Q-Learning (CQL) avoids "
            "overestimating rarely tried actions, and Safe CMDP enforces a risk budget against Red recovery days."
        ),
    },
    {
        "term": "Gaussian Process (GP) & Conformal Prediction",
        "category": "Uncertainty Quantification",
        "plain_english": (
            "Instead of a single point guess, GPs model smooth curves with uncertainty bands, and Conformal Prediction constructs mathematically calibrated "
            "90% prediction intervals that guarantee the true value falls inside the band ~90% of the time."
        ),
    },
    {
        "term": "Gaussian Hidden Markov Model (HMM)",
        "category": "Latent State Modeling",
        "plain_english": (
            "Automatically discovers hidden multi-day physiological states (like 'Peak Fitness', 'Solid Base', 'High-Load / Fatigued') from daily RHR, HRV, "
            "recovery, and strain, and estimates the probability of transitioning between states."
        ),
    },
    {
        "term": "Dynamic Graphs, Graphical Lasso & NOTEARS Causal DAG",
        "category": "Network & Causal Discovery",
        "plain_english": (
            "Treats biometrics as a connected network. Graphical Lasso separates direct physiological links from indirect echoes, while NOTEARS searches "
            "for a directed cause-and-effect flowchart (DAG) directly from daily time-series data."
        ),
    },
    {
        "term": "RNN, GRU, LSTM, TCN & Neural ODE",
        "category": "Sequence Deep Learning",
        "plain_english": (
            "Neural networks built for multi-day sequences. They read sliding windows of past days (e.g., 7–14 days of strain, sleep, RHR, HRV) to detect "
            "upcoming fatigue or RHR spikes, with Neural ODEs modeling continuous smooth physiological drift."
        ),
    },
    {
        "term": "Agent-Based Modeling (ABM Digital Twin)",
        "category": "Simulation",
        "plain_english": (
            "Simulates 200 virtual copies of your physiology over 90 days using parameters calibrated to your own health.db, letting you safely test "
            "alternative training and nutrition strategies before trying them in real life."
        ),
    },
    {
        "term": "Generative AI (TimeGAN, Diffusion, VAE) & Semantic RAG",
        "category": "Generative & Retrieval AI",
        "plain_english": (
            "TimeGAN and Conditional Diffusion generate realistic synthetic health trajectories and probabilistic 5-day forecasts; Semantic RAG embeds "
            "your meal descriptions so you can search your food history by plain-English intent (e.g., 'high protein homemade dinner low sodium')."
        ),
    },
]


MODULE_EXPLANATIONS: dict[str, ModuleExplanation] = {
    # ==================== REPORTING ====================
    "daily_brief": ModuleExplanation(
        question="What is my current readiness, recent training load, sleep trend, and nutrition status today?",
        data="Latest 7–30 days from WHOOP, Garmin activities, Google Health, and Macroscope nutrition in health.db.",
        method="Deduplicates overlapping Garmin/WHOOP workouts, computes rolling 7d/30d baselines, and generates 3 visual trend charts plus Markdown & HTML briefs.",
        interpretation="Provides an at-a-glance operational morning briefing showing recovery zone, recent mileage/strain balance, and whether key markers (RHR, HRV, sleep) are above or below your personal baseline.",
    ),

    # ==================== CAUSAL INFERENCE (12) ====================
    "run_advanced_causal": ModuleExplanation(
        question="What is the true causal effect of running, strength training, high strain, high sodium, sleep extension, and WFH on next-day recovery, HRV, and RHR?",
        data="1,509 daily WHOOP/Garmin rows (2022–2026) and 136 Macroscope nutrition days.",
        method="Runs 5 causal estimators: XGBoost Double Machine Learning (DML) controlling for prior health/strain/sleep, Difference-in-Differences (DiD) for office vs. WFH, dose-response curves, mediation, and sleep-extension ATE.",
        interpretation=(
            "Running causally lowers next-morning recovery by −4.1% pts (p < 0.0001), drops HRV by −1.77 ms (p = 0.005), and raises RHR by +1.45 bpm (p < 0.0001). "
            "Strength training trends positive (+1.75% recovery, −0.26 bpm RHR). High sodium (>3g) causally raises next-day RHR by +0.63 bpm (p = 0.029). "
            "Adding +1 hr of sleep causally boosts HRV by +1.23 ms (p = 0.009) and improves running efficiency (+0.039, p = 0.0008)."
        ),
    ),
    "run_bayesian_causal": ModuleExplanation(
        question="How certain (in exact probability %) are we that each lifestyle/training lever helps or hurts next-day RHR, HRV, and recovery?",
        data="1,509 daily WHOOP/Garmin rows and 136 matched Macroscope nutrition days.",
        method="Combines 5-fold cross-fitted XGBoost DML residuals with a Bayesian Normal-Normal conjugate posterior to compute 95% credible intervals (HDI) and exact probabilities like P(effect > 0).",
        interpretation=(
            "Near-100% posterior certainty that running raises next-day RHR (+1.45 bpm, P>0 = 100%) and lowers recovery (−4.06%, P<0 = 100%), "
            "and that +1 hr of sleep increases HRV (+1.23 ms, P>0 = 100%). High sodium (>3g) has a 98.7% probability of raising RHR (+0.63 bpm), "
            "while strength training has a 94% probability of lifting next-day recovery (+1.73%)."
        ),
    ),
    "run_causal_impact_cycling": ModuleExplanation(
        question="Did ramping up cycling volume in Oct–Dec 2026 causally improve running efficiency and autonomic fitness compared to what would have happened without cycling?",
        data="2026 running efficiency (90 pre-period vs. 15 post-period runs) and daily WHOOP RHR/HRV (273 pre vs. 83 post days; cycling jumped from 4.9h to 16.2h).",
        method="CausalImpact-style regularized structural time-series model trained on Jan–Sep 2026 to project a synthetic 'no-cycling-ramp' counterfactual into Oct–Dec 2026.",
        interpretation=(
            "Running Efficiency Factor outperformed the no-cycling counterfactual by +0.037 (+3.4%, 95% CI [+0.002, +0.068], p = 0.038). "
            "RHR ran slightly higher (+0.71 bpm, likely reflecting seasonal/illness load in late 2026), while HRV showed no statistically significant loss (p > 0.10)."
        ),
    ),
    "run_causal_uplift": ModuleExplanation(
        question="On WHICH specific days does sleeping ≥7 hours create the biggest jump in next-day Green recovery probability?",
        data="1,500+ WHOOP nights with treatment T = (sleep ≥ 7.0h) and outcome Y = (next-day Green recovery ≥ 67%).",
        method="Trains three causal uplift meta-learners (T-Learner, X-Learner, R-Learner/DML) and evaluates targeting efficiency using Qini and AUUC uplift curves.",
        interpretation=(
            "The X-Learner achieves the strongest positive uplift (Qini = 0.129, AUUC gain = +0.026 over random), proving sleep's benefit is heterogeneous: "
            "prioritizing ≥7h sleep delivers the largest Green-recovery payoff on days when prior 3-day strain is elevated or baseline RHR is creeping up."
        ),
    ),
    "run_cox_model": ModuleExplanation(
        question="What increases or decreases the daily risk of breaking a consecutive Green recovery streak?",
        data="1,500+ WHOOP daily observations organized into multi-day Green recovery streaks.",
        method="Fits a Time-Varying Cox Proportional Hazards survival model (lifelines) estimating hazard ratios (HR) for strain, running, strength, sleep, and autonomic drift.",
        interpretation=(
            "Achieves concordance index 0.605. Running days carry a ~39% higher daily hazard of ending a Green streak (HR = 1.39, p = 0.099) and higher strain modestly "
            "raises streak-break risk (HR = 1.03 per strain point), confirming that back-to-back high-strain run days are the primary streak breaker."
        ),
    ),
    "run_cycling_cadence_causal": ModuleExplanation(
        question="Does cycling cross-training actually cause faster running cadence (steps per minute), or is that just correlation with fitter seasons?",
        data="732 Garmin runs (2020–2026) paired with trailing 14-day cycling volume.",
        method="Progressive fixed-effects OLS adding pace, distance, elevation, fitness, and Year fixed effects step-by-step to test whether the cadence boost survives confounders.",
        interpretation=(
            "Naive correlation shows +1.69 spm higher running cadence (95% CI [+0.95, +2.43], p < 0.0001) after cycling blocks. "
            "Progressive controls test how much of that lift persists within the same year and pace band, separating true neuromuscular turnover benefits from seasonal fitness trends."
        ),
    ),
    "run_cycling_synthetic_control": ModuleExplanation(
        question="When taking a break from running, does cycling preserve running efficiency and VO2 Max better than taking time completely off?",
        data="Multi-day running gap episodes from Garmin/WHOOP (2020–2026) grouped into No Cycling (<0.5h), Light Cycling (0.5–3h), and Heavy Cycling (>3h).",
        method="Compares return-to-run Efficiency Factor (ΔEF) and VO2 Max retention across matched gap episodes using synthetic control weighting.",
        interpretation=(
            "Light cycling during running breaks (0.5–3.0h, n = 11) preserved and even slightly improved return-to-run efficiency (ΔEF = +0.013, 14d ΔEF = +0.010), "
            "whereas zero-cycling breaks (n = 9) saw efficiency drop (ΔEF = −0.019) — showing light cross-training acts as an effective aerobic bridge."
        ),
    ),
    "run_glucose_causal": ModuleExplanation(
        question="Controlling for sensor era, strain, and sleep, what daily behaviors causally shift mean and overnight fasting blood glucose?",
        data="Clean Dexcom Stelo CGM days paired with WHOOP, Garmin, and Macroscope nutrition logs.",
        method="Estimates era-, strain-, and sleep-adjusted Average Treatment Effects (ATEs in mg/dL) with heteroskedasticity-robust standard errors across exercise, sleep, and diet levers.",
        interpretation=(
            "Isolates true within-era glycemic drivers from sensor-batch shifts, quantifying how running, sleep duration, carbohydrate load, and meal timing shift "
            "both 24-hour average glucose and overnight fasting baselines."
        ),
    ),
    "run_journal_3_4_5": ModuleExplanation(
        question="Do lifestyle habits in the WHOOP Journal have delayed 2-day ('hangover') effects, dose-response curves, or interaction effects?",
        data="95,263 WHOOP Journal rows across 1,123 days merged with Day t+1 and Day t+2 WHOOP recovery, HRV, and RHR.",
        method="Fits heteroskedasticity-robust (HC3) lagged regressions comparing Day +1 vs. Day +2 effects, habit interactions, and habit clusters.",
        interpretation=(
            "Reveals that certain stressors and recovery habits don't just hit the next morning — they echo into Day +2 ('hangover' effects), helping explain "
            "unexpected Yellow/Red days 48 hours after heavy stress, travel, or late nights."
        ),
    ),
    "run_journal_causal": ModuleExplanation(
        question="Which of your 196 WHOOP Journal habits have the strongest TRUE causal impact on next-morning recovery, RHR, and HRV?",
        data="1,000+ WHOOP days across the most frequently logged journal habits (≥25 yes and ≥25 no days each).",
        method="5-fold cross-fitted Augmented Inverse Probability Weighting (AIPW / DML) controlling for baseline recovery/RHR/HRV, strain, sleep, weekend, year, and illness — compared side-by-side against naive unadjusted averages.",
        interpretation=(
            "Top positive causal levers: Connecting with family/friends (+3.84% recovery, z = 3.07, −0.59 bpm RHR, +2.41 ms HRV) and taking a vacation day (+2.81%). "
            "Biggest causal drags: Working from home (−4.36% recovery, z = −4.31, −3.16 ms HRV) and late work/stress (−4.22%, z = −4.54)."
        ),
    ),
    "run_journal_causal_suite5": ModuleExplanation(
        question="HOW do work stress and WFH hurt recovery — by shortening sleep, or directly through nervous-system (autonomic) stress?",
        data="WHOOP Journal + daily WHOOP sleep/recovery/HRV + Google Health + activities.",
        method="Runs 5 deep causal lenses including Causal Mediation Analysis, decomposing each habit's total effect into an indirect path (via sleep hours) vs. a direct autonomic path.",
        interpretation=(
            "Work video calls (−4.32% total recovery; −4.68% direct autonomic) and WFH (−4.13% total; −4.19% direct autonomic) hurt recovery almost entirely "
            "through direct nervous-system stress rather than reduced sleep duration — meaning stress decompression matters as much as bedtime."
        ),
    ),
    "run_rdd_analysis": ModuleExplanation(
        question="Does crossing an arbitrary app threshold (like seeing a 67% WHOOP Green badge vs. 66% Yellow) causally change how hard you train that day?",
        data="WHOOP daily recovery and same-day strain around the 67% Green cutoff (narrow ±8 pt bandwidth: 266 Yellow vs. 308 Green days).",
        method="Local linear Regression Discontinuity Design (RDD) across multiple bandwidths around the exact 67% cutoff.",
        interpretation=(
            "No abrupt jump at 67% (τ = −0.06 strain, 95% CI [−1.67, +1.56], p = 0.947) — meaning you pace workouts smoothly based on how you actually feel "
            "rather than mechanically over-reacting to a 1-point color change in the app."
        ),
    ),
    "run_sleep_architecture_causal": ModuleExplanation(
        question="Which daily habits, workouts, and journal behaviors causally expand or shrink your Deep sleep, REM sleep, and total sleep duration?",
        data="1,527 WHOOP sleep nights paired with Garmin/WHOOP workouts, sleep consistency, and WHOOP Journal entries (baseline average: 100.0 min Deep + 141.5 min REM = 241.5 min restorative sleep per 7.05h night).",
        method="5-fold cross-fitted Double Machine Learning (DML) controlling for prior sleep debt, baseline RHR/HRV, day of week, and season across Deep, REM, and Total Sleep minutes.",
        interpretation=(
            "High Sleep Consistency (≥80%) is the top causal duration lever (+7.4 min total sleep, +2.6 min REM), followed by Strength training (+6.6 min total sleep). "
            "Running days causally boost REM sleep (+3.53 min, z = 1.92) without eroding Deep sleep. Crucially, WFH and screen-in-bed slightly lengthen sleep (+3–6 min) "
            "yet still reduce next-morning WHOOP recovery — confirming autonomic stress, not lost sleep stages, explains WFH recovery drops."
        ),
    ),
    "run_travel_impact": ModuleExplanation(
        question="How do flights, jet lag, sleeping away from home, vacation days, and multi-timezone trips (+6h/+8h Eastbound, -3h Westbound, and Return Home) affect your recovery, RHR, HRV, and sleep?",
        data="1,500+ WHOOP days with timezone offsets, 943 fully journaled travel days (31 flights, 32 jet-lag days, 126 vacation days, 307 nights away from home), Google Health steps, and 7 major multi-timezone trips including April 2024 Spain (Barcelona / El Campello / Relleu).",
        method="HC3-robust Year-Fixed-Effects OLS controlling for alcohol, late meals, and prior-day strain, paired with Day -2 to Day +7 pooled timezone-shift event studies (Outbound Eastbound, Outbound Westbound, Return Home) and the April 2024 Spain case study.",
        interpretation=(
            "Outbound +6h to +8h Eastbound flights cause a sharp 48h sleep-deprivation hit (Day 0 Recovery 28.7%, −44% vs baseline, 3.3h sleep, −174m Deep+REM), "
            "but you adapt remarkably fast — rebounding to 82.0% Green (+8.9%, RHR −2.3 bpm) by Day +2. Vacation days causally lift Recovery +6.0% (p=0.0004) and HRV +3.7 ms (p=0.001) "
            "(during April 2024 Spain settled days you averaged ~79% recovery, 37–39 bpm RHR, and 155–164 ms HRV). "
            "Your real hidden trap is Return Home Days +4 to +7 (55–63% recovery, HRV −10 to −13 ms) when return-flight fatigue collides with work stress and jumping straight back into high strain."
        ),
    ),
    "run_bedroom_habits_causal": ModuleExplanation(
        question="How do everyday bedroom and lifestyle micro-habits — cat in bedroom, shared bed, sleep noise, morning sunlight, hot pre-bed showers, stretching, outdoors, and social media — causally affect sleep and recovery?",
        data="401 to 1,109 WHOOP Journal nights per habit (including 764 cat-in-bedroom nights, 706 shared-bed nights, 727 sleep-noise nights, 355 morning-sunlight nights, 187 stretching days, and 185 social-media days).",
        method="HC3-robust Year-Fixed-Effects OLS controlling for alcohol, late meals, vacation days, and prior-day strain across Recovery %, RHR, HRV, Total Sleep, Deep, REM, and Sleep Efficiency.",
        interpretation=(
            "Verdict on your cat: innocent! Sleeping with a cat in the bedroom associates with +17.3 min more total sleep, +12.0 min more REM, and +2.81% higher Recovery (p = 0.061) with zero efficiency drop (+0.04%). "
            "Shared bed shows a similar cozy pattern (+15.5 min sleep, +11.8 min REM), and stretching trends positive (+1.65% recovery, +1.24 ms HRV). "
            "By contrast, social media (+2.03 bpm RHR, −5.50 ms HRV) and sleep noise (+1.41 bpm RHR, −4.04 ms HRV) show quiet sympathetic drags."
        ),
    ),
    "run_alcohol_caffeine_playbook": ModuleExplanation(
        question="How strongly do alcohol and caffeine impact recovery and running efficiency, and which damage-control habits actually cut the penalty on drinking nights?",
        data="1,092 fully journaled WHOOP days (233 alcohol days, 810 caffeine days) plus 338 journaled Garmin runs.",
        method="HC3-robust Year-Fixed-Effects OLS for main alcohol & caffeine effects, plus stratified damage-control interaction tests on alcohol nights (hydration, avoiding late meals, vacation context, screen-in-bed, morning sunlight).",
        interpretation=(
            "Alcohol reduces Recovery by −4.26% (p < 0.001), raises RHR +0.87 bpm (p < 0.001), and drops HRV −2.69 ms (p = 0.001). "
            "The #1 damage-control lever is avoiding late meals on drinking nights: Alcohol without a late meal holds 69.0% Green recovery vs. 55.7% when combined with late food — a massive +13.2% recovery swing (p = 0.001), −1.74 bpm RHR, and +10.4 ms HRV! "
            "Vacation (+4.8%) and hydration (+3.0%) also cushion the hit. Caffeine boosts running efficiency (+0.0213 EF, p = 0.097) with zero recovery loss (−0.16%), though it quietly elevates overnight RHR (+1.27 bpm, p < 0.001) and lowers HRV (−3.69 ms)."
        ),
    ),

    # ==================== HEALTH MMM (3) ====================
    "run_health_mmm": ModuleExplanation(
        question="How does each workout type (running, cycling, strength, walking) carry over across weeks to build VO2 Max, and what is the optimal 6 hr/wk split?",
        data="266 observed Garmin VO2 Max weeks (2020–2026) and 1,500+ WHOOP recovery days paired with deduplicated activity hours.",
        method="Fits Geometric Adstock carryover (decay α) + Hill diminishing-returns saturation (half-saturation k) with Ridge regression and an SLSQP constrained budget optimizer.",
        interpretation=(
            "Explains R² = 0.368 of weekly VO2 Max (MAE = 1.79 pts). Running has a long 6.6-week aerobic half-life (α = 0.90) and contributes +1.16 VO2 pts above baseline. "
            "Note: unconstrained Ridge can assign negative weights to correlated channels (cycling/strength), which is why the Bayesian Non-Negative MMM below is preferred for budget splits."
        ),
    ),
    "run_bayesian_mmm_comparison": ModuleExplanation(
        question="When we enforce realistic physics (workouts cannot directly destroy aerobic capacity), what is the optimal weekly training mix?",
        data="Same 266-week VO2 Max panel (2020–2026) comparing unconstrained Ridge MMM vs. Bayesian HalfNormal non-negative MAP MMM with bootstrap 90% CIs.",
        method="Constrains channel betas ≥ 0 via HalfNormal priors (Google Meridian / PyMC-Marketing style) and solves for the optimal 6.0 hr/wk training budget.",
        interpretation=(
            "Achieves R² = 0.335 (MAE = 1.81 pts) with clean, physiologically coherent attribution: Running (β = +10.7, 8.2-wk half-life) and Walking (β = +6.5, 3.6-wk half-life) "
            "drive VO2 Max gains. Optimal 6.0 hr/wk VO2 budget: 3.70h Running + 2.30h Walking (+0.60 VO2 pts marginal ROI per +0.5h), vs. your 2026 actual 1.70h Run / 1.35h Walk."
        ),
    ),
    "run_pymc_marketing_mmm": ModuleExplanation(
        question="Do full Bayesian MCMC posterior simulations confirm the VO2 Max adstock, saturation, and channel attribution results?",
        data="294-week timeline (2020–2025, 258 raw observed Garmin VO2 Max weeks) across Running, Cycling, Strength, and Walking.",
        method="Full PyMC-Marketing (v1.6.1) Bayesian MMM using NUTS Hamiltonian Monte Carlo (2 chains × 400 draws, target_accept = 0.90) with geometric adstock and logistic saturation.",
        interpretation=(
            "Confirms full posterior uncertainty bounds over every channel's adstock decay, saturation curve, and weekly VO2 Max contribution — validating the faster MAP "
            "approximation with full MCMC convergence diagnostics."
        ),
    ),

    # ==================== GLUCOSE / CGM (24) ====================
    "run_cgm_analysis": ModuleExplanation(
        question="What does my overall continuous glucose profile look like across sensor blocks, time of day, and clinical stability targets?",
        data="Dexcom Stelo CGM readings across 53 days (2025–2026) broken down by sensor block and hour of day.",
        method="Computes clinical CGM metrics — Mean, SD, Median, Max, Time-in-Range (70–140 mg/dL), % >140 mg/dL, Coefficient of Variation (CV%), and diurnal curves.",
        interpretation=(
            "Excellent metabolic health overall (mean 109.8 mg/dL, 91.4% TIR 70–140, GMI 5.94%). Sensor blocks in May–Jun 2025 averaged 97–100 mg/dL with ~98.5–98.9% TIR "
            "and ultra-low CV (~15%), whereas Jan 2026 ran noticeably higher — highlighting meaningful cross-era baseline shifts."
        ),
    ),
    "run_cgm_diet_corr": ModuleExplanation(
        question="At the daily summary level, which nutrition totals (sugar, carbs, fiber, meal timing) correlate with daily glucose averages and spikes?",
        data="15 complete Jan 2026 days pairing Dexcom Stelo CGM with full Macroscope meal logs.",
        method="Computes Pearson/Spearman correlations between daily macro totals, late-meal counts, and daily CGM metrics (mean, CV%, % >140 mg/dL).",
        interpretation=(
            "Daily sugar trends positively with mean glucose (r = +0.44), while small-sample (n = 15) daily correlations like late meals vs. % >140 (r = −0.64) "
            "reflect specific Jan 2026 meal patterns — showing why meal-level postprandial modeling (below) is much sharper than 24-hour daily totals."
        ),
    ),
    "run_cgm_performance_metrics": ModuleExplanation(
        question="How does blood glucose behave during runs, and does pre-run or overnight glucose affect running pace and efficiency?",
        data="Garmin runs overlapping with Dexcom Stelo CGM readings (pre-run 30m glucose, during-run glucose, glucose drop, and running metrics).",
        method="Aligns exact run timestamps to 5-minute CGM readings to compute intra-run glucose delta (ΔBG), Efficiency Factor, cadence, and ground contact time.",
        interpretation=(
            "Aerobic runs consistently pull blood glucose downward during exercise (often −7 to −43 mg/dL over 2–5 miles) as muscles clear glucose independently of insulin, "
            "confirming running is one of the fastest levers for flattening post-meal glycemic excursions."
        ),
    ),
    "run_glucose_ml_predictor": ModuleExplanation(
        question="Can we predict overnight fasting and 24-hour mean blood glucose purely from non-invasive wearables (no CGM needed)?",
        data="48–49 overlapping CGM + multi-wearable days (Pixel Watch, WHOOP, Garmin, nutrition).",
        method="Leave-One-Out Cross-Validation (LOOCV) comparing Ridge, Random Forest, and Gradient Boosting regressors on daily wearable summaries.",
        interpretation=(
            "Ridge achieves strong cross-era daily accuracy on overnight fasting glucose (R² = +0.733, r = +0.856, MAE = 6.00 mg/dL), outperforming heavier tree models "
            "on small-N daily data by preventing overfitting."
        ),
    ),
    "run_glucose_shap": ModuleExplanation(
        question="WHICH specific wearable features and feature interactions drive the non-invasive glucose predictions?",
        data="Hourly Pixel Watch + CGM dataset (17 features across all paired hours).",
        method="Fits an ExtraTrees glucose regressor and computes exact TreeSHAP values and pairwise SHAP interaction strengths.",
        interpretation=(
            "The strongest interaction is time-of-day (sin_hr) × Pixel RHR (interaction = 1.71), followed by circadian phase (sin_hr × cos_hr = 1.21) and "
            "Pixel RHR × respiratory rate (0.92) — showing that wearable glucose prediction relies on combining your daily baseline (RHR) with your diurnal rhythm."
        ),
    ),
    "run_2s_hr_glucose_model": ModuleExplanation(
        question="Does ultra-high-resolution 2-second Pixel Watch heart rate contain enough autonomic signal to estimate 5-minute blood glucose?",
        data="Cached 2-second Pixel Watch HR (20k–37k samples/day) aligned to 5-minute Dexcom Stelo CGM readings.",
        method="Engineers short-window autonomic features (mean HR, HR volatility/RMSSD proxy, 15–60 min lag slopes) and trains blocked/out-of-day predictors.",
        interpretation=(
            "Demonstrates that 2-second HR features capture meal-induced heart-rate acceleration (postprandial thermogenesis/autonomic shift) and circadian waves, "
            "forming the core input pipeline for the 5-minute non-invasive glucose models."
        ),
    ),
    "run_glucofm_style_model": ModuleExplanation(
        question="Can a GlucoFM-style dual-stream foundation architecture (combining continuous state + discrete meal/exercise events) beat a simple persistence forecast?",
        data="3,513 two-hour-to-two-hour (2h → 2h) CGM forecast windows across 52 days.",
        method="Benchmarks a Persistence baseline ('future glucose = current glucose'), a Single-Stream PyTorch Transformer on raw CGM, and a Dual-Stream State+Event model.",
        interpretation=(
            "Persistence is a tough baseline at MAE = 13.24 mg/dL, while the raw single-stream Transformer scores 13.83 mg/dL and State+Event ExtraTrees reaches 13.36 mg/dL — "
            "honestly illustrating that on ~52 days of data, simple models and event features rival deep transformers."
        ),
    ),
    "run_multimodal_glucose_dl": ModuleExplanation(
        question="Across ALL available wearable and diet features, which ML or deep learning architecture predicts hourly and daily glucose most accurately?",
        data="1,157 paired hours across 45–53 CGM days with full multi-wearable + meal features.",
        method="Strict 5-Fold Date-Grouped Cross-Validation (never leaking same-day hours) benchmarking Ridge, ExtraTrees, XGBoost, LightGBM, PyTorch Tabular ResNet, Bi-GRU, and Transformer, plus daily LOOCV.",
        interpretation=(
            "ExtraTrees leads hourly prediction (R² = 0.692, r = 0.832, within-era r = 0.622, MAE = 8.47 mg/dL), closely followed by XGBoost (R² = 0.666, MAE = 8.74 mg/dL) — "
            "confirming regularized tree ensembles beat deep sequence networks on ~1,100 hours of personal data."
        ),
    ),
    "run_advanced_6_glucose_ai": ModuleExplanation(
        question="Can mechanistic physiology (Bergman Minimal Model ODE) and NLP food-name embeddings improve personal glycemic modeling?",
        data="108–111 CGM-paired meals across Jan 2026 (n = 77) and Dec 2026 (n = 12).",
        method="Fits a differential-equation insulin-glucose model (Bergman ODE: insulin sensitivity S_I, glucose effectiveness S_G, gut absorption k_abs) plus NLP meal-name embeddings and 4 additional glycemic AI architectures.",
        interpretation=(
            "The physiological ODE achieves 13.75–15.25 mg/dL meal trajectory MAE and directly estimates your personal gut absorption speed (k_abs ≈ 0.008–0.010/min) "
            "and insulin sensitivity differences between Jan 2026 and Dec 2026."
        ),
    ),
    "analyze_personal_diet_sensitivity": ModuleExplanation(
        question="Holding carbs, starting glucose, and time of day equal, which specific food categories spike YOUR blood sugar more or less than expected?",
        data="111 CGM-paired Macroscope meals grouped into 8 food categories.",
        method="Fits a baseline expectation model for meal peak rise from carbs, pre-meal BG, time, and era, then ranks each food category by its 'Excess Rise' (actual minus expected).",
        interpretation=(
            "Your #1 personal spiker is Rice & Noodles / Pasta (+52.8 mg/dL mean spike, +18.2 mg/dL excess above expectation), followed by Liquid Sugar / Juice (+43.7 mg/dL, +8.8 excess) "
            "and Bread/Pizza (+37.4 mg/dL). Sweets/Dark Chocolate (−6.0 mg/dL excess) and mixed lower-GI meals spike less than pure starches per gram of carb."
        ),
    ),
    "analyze_pixel_hr_vs_glucose": ModuleExplanation(
        question="How strongly does Pixel Watch heart rate correlate with blood glucose — both across days and minute-by-minute within a single day?",
        data="49 overlapping daily Pixel + CGM records plus 113 paired 5-minute intraday points on Dec 13, 2026.",
        method="Separates overall daily correlation from within-era correlation (2025 vs. Jan–Feb 2026) and tests same-time vs. 15-minute lagged intraday 2-second HR.",
        interpretation=(
            "Important nuance revealed: Daily Pixel RHR tracks 24h mean glucose at r = +0.886 (p = 2.85e-17) across eras, but within a single era the daily correlation is modest "
            "(r = +0.11 to +0.13). Intraday, however, 15-minute lagged 2-second HR genuinely tracks live 5-minute glucose rises at r = +0.498 (p = 2.05e-8)."
        ),
    ),
    "train_latest_glucose_models": ModuleExplanation(
        question="When retrained on ALL latest Dec 2026 paired 2-second HR + Stelo CGM + nutrition data, how accurate is non-invasive 5-minute glucose prediction?",
        data="All paired 5-minute Stelo CGM + 2-second Pixel HR + meal windows through Dec 16–19, 2026.",
        method="Evaluates both Leave-One-Day-Out (LODO) and Blocked Cross-Validation (BCV) across HR-only, HR+Nutrition, and HR+Nutrition+Baseline models (Ridge vs. ExtraTrees).",
        interpretation=(
            "Adding nutrition to 2-second HR improves LODO MAE from 12.46 to 12.25 mg/dL (ExtraTrees, R² = +0.348, r = +0.599; BCV MAE = 12.04 mg/dL) — "
            "substantially outperforming linear Ridge (MAE = 14.8–15.1 mg/dL)."
        ),
    ),
    "explain_single_day_glucose": ModuleExplanation(
        question="On a single completely unseen day, WHY did the wearable model predict each hourly glucose level compared to actual Stelo readings?",
        data="Single held-out day evaluated strictly out-of-fold using hourly Pixel Watch + multi-wearable features.",
        method="Generates hour-by-hour out-of-fold predictions alongside feature values (e.g., Pixel RHR = 45 bpm vs. WHOOP RHR = 41 bpm) and SHAP explanations.",
        interpretation=(
            "Diagnoses exactly when and why predictions match or diverge from actual CGM — showing how elevated daily RHR shifts the predicted baseline upward "
            "while meal timing explains residual afternoon excursions."
        ),
    ),
    "plot_daily_pixel_vs_glucose": ModuleExplanation(
        question="Across all 49 overlapping days, how closely does a Pixel-Watch-only model track actual daily Stelo CGM averages?",
        data="49 overlapping Pixel Watch + Dexcom Stelo CGM days (13 Pixel-only features).",
        method="Strict Leave-One-Out Cross-Validation (LOOCV) plotting predicted vs. actual 24h mean glucose day by day.",
        interpretation=(
            "Achieves R² = +0.873, r = +0.935, MAE = 4.21 mg/dL (RMSE = 5.32 mg/dL) overall, while transparently reporting within-era r = +0.158 — "
            "confirming Pixel Watch reliably detects multi-week glycemic regime shifts."
        ),
    ),
    "plot_pixel_hourly_good_vs_bad": ModuleExplanation(
        question="Which days are easiest vs. hardest for a Pixel-Watch-only hourly glucose predictor, and what separates them?",
        data="All paired Pixel Watch + Stelo CGM days ranked by hourly out-of-fold MAE.",
        method="Plots hour-by-hour actual vs. predicted curves for the 5 lowest-error ('best') days alongside the 5 highest-error ('hardest') days.",
        interpretation=(
            "Steady routine days with predictable meals are tracked within a few mg/dL, whereas days with large unlogged carb spikes or unusual late meals drive "
            "the majority of hourly errors — proving why meal logging is the key accuracy multiplier."
        ),
    ),
    "analyze_lunch_response": ModuleExplanation(
        question="How did blood glucose respond minute-by-minute after a specific logged lunch (Dec 13, 75g carbs, 37g protein, 24g fat)?",
        data="122 five-minute Stelo CGM readings on 2026-12-13 following the 13:06 EST lunch.",
        method="Computes pre-meal trough, peak excursion, clearance slope (mg/dL per min), 1h/2h/3h post-meal levels, nadir, and incremental AUC (iAUC).",
        interpretation=(
            "Glucose peaked at 178 mg/dL (+39–45 mg/dL excursion), cleared briskly at 1.60 mg/dL/min back to 106 mg/dL within 45 min, and settled at 98 mg/dL at 2 hours — "
            "a textbook healthy insulin-clearance response."
        ),
    ),
    "predict_today_glucose": ModuleExplanation(
        question="Before seeing Dec 13 CGM data, what hourly and daily glucose levels did our wearable model forecast under actual vs. healthy-baseline RHR?",
        data="Historical multi-modal CGM panel trained to forecast 2026-12-13 under actual Pixel RHR (45 bpm) vs. healthy-reference RHR (38 bpm).",
        method="Trains ExtraTrees hourly, daily, and overnight models on prior days and runs sensitivity scenarios for RHR baseline.",
        interpretation=(
            "Predicted 126.4 mg/dL daily mean under elevated RHR (45 bpm) vs. 105.9 mg/dL under healthy baseline RHR (38 bpm) — demonstrating how strongly "
            "a +7 bpm RHR elevation (e.g., illness/stress) shifts predicted baseline glucose."
        ),
    ),
    "predict_tomorrow_glucose": ModuleExplanation(
        question="What did the next-day forward forecast predict for Monday, Dec 14 under a typical vs. active/clean meal plan?",
        data="Historical CGM panel calibrated with Dec 13 afternoon steady-state readings.",
        method="ExtraTrees daily & hourly forecaster comparing two meal/activity scenarios for 2026-12-14.",
        interpretation=(
            "Projected a 109.0 mg/dL daily mean and 96.9–98.0 mg/dL overnight fasting glucose under healthy baseline physiology — providing a concrete forward test benchmark."
        ),
    ),
    "compare_today_pred_vs_stelo": ModuleExplanation(
        question="How close was our blind Dec 13 hourly forecast once actual Dexcom Stelo readings came in?",
        data="Observed Dec 13 Stelo CGM readings compared hour-by-hour against both Direct (RHR=45) and Healthy-Reference (RHR=38) forecasts.",
        method="Computes hourly signed error and MAE across the observed afternoon window.",
        interpretation=(
            "Direct RHR=45 nailed the 13:00 peak within −1.5 mg/dL (149.5 vs. 148.0), while the Healthy-Ref model tracked the 14:00 clearance much closer (−6.2 vs. −19.7 mg/dL), "
            "showing that combining live bias calibration with wearable baselines dramatically improves intraday accuracy."
        ),
    ),
    "run_calibrated_today_glucose": ModuleExplanation(
        question="How much does a simple 1-point bias calibration improve the Dec 13 hourly wearable glucose forecast?",
        data="Dec 13 observed afternoon Stelo window (13:00–15:00) + full-day hourly forecast.",
        method="Applies healthy-baseline calibration adjustment to the ExtraTrees hourly trajectory and re-scores error.",
        interpretation=(
            "Slashed the 3-hour observed MAE from 20.1 mg/dL down to 7.8 mg/dL and projected a realistic 109.3 mg/dL daily mean (93.4 mg/dL overnight fasting) — "
            "showing that even occasional fingerstick/CGM anchor points make wearable estimation clinically useful."
        ),
    ),
    "plot_today_2s_hr_actual_vs_pred": ModuleExplanation(
        question="When trained ONLY on Dec 13 and tested strictly blind on Dec 14, how well does the 2-second HR model track 5-minute Stelo CGM?",
        data="Paired 2-second Pixel HR + 5-minute Stelo readings on Dec 13 (train) and Dec 14 (blind test).",
        method="Strict out-of-day generalization test (Train Dec 13 → Test Dec 14) comparing Ridge and ExtraTrees against within-day blocked CV.",
        interpretation=(
            "Strict out-of-day error hit MAE = 11.79 mg/dL (Ridge) and 11.99 mg/dL (ExtraTrees) — proving the 2-second HR model generalizes across days "
            "rather than merely memorizing single-day noise."
        ),
    ),
    "plot_dec15_actual_vs_pred": ModuleExplanation(
        question="How did zero-leakage 5-minute predictions perform on Dec 15 using 2-second HR alone vs. HR + Nutrition?",
        data="All prior days trained strictly before Dec 15, evaluated blind on Dec 15 5-minute Stelo points.",
        method="Zero-leakage forward evaluation reporting MAE, RMSE, MAPE, r, and clinical accuracy bands (% within ±15 and ±20 mg/dL).",
        interpretation=(
            "Adding nutrition improved 5-minute MAE from 14.18 to 12.62 mg/dL (MAPE 11.4%, r = +0.516), with 69.6% of readings within ±15 mg/dL and 81.1% within ±20 mg/dL."
        ),
    ),
    "run_learning_curve_dec16": ModuleExplanation(
        question="How fast does non-invasive glucose prediction accuracy improve as we accumulate more paired CGM + 2-second HR training days (1 day → 3 days)?",
        data="893 paired 5-minute points across Dec 13–16 (testing blind on Dec 16, n = 276 points).",
        method="Progressively expands training set from 1 day (Dec 13) to 3 days (Dec 13–15) and tracks blind Dec 16 MAE and correlation.",
        interpretation=(
            "Even with just 1 training day, HR+Nutrition Ridge achieved MAE = 12.95 mg/dL (r = +0.617) vs. 19.23 mg/dL for HR-only — showing strong sample efficiency "
            "and confirming that adding meal context cuts error by ~33% in low-data regimes."
        ),
    ),
    "predict_dec19_full_day": ModuleExplanation(
        question="Without wearing a CGM on Saturday, Dec 19, what was my estimated full-day 5-minute glucose curve from 2-second Pixel HR and 19 logged meal items?",
        data="271 five-minute intervals on 2026-12-19 (00:00–23:20 EST) with 35,256 2-second HR samples and 19 logged food items (231g carbs).",
        method="Applies the retrained multi-day HR + Nutrition + Baseline ensemble to reconstruct a full 24-hour non-invasive glucose curve.",
        interpretation=(
            "Estimated a clean 109.5 mg/dL full-day average (99.9 overnight, 114.4 awake, peak 130.3, min 87.1, estimated 100% TIR 70–140 mg/dL) — "
            "demonstrating real-world CGM-free glycemic monitoring."
        ),
    ),

    # ==================== PHYSIOLOGY & NUTRITION (5) ====================
    "analyze_hr_dec9": ModuleExplanation(
        question="Outside of workouts, when did my heart rate spike during the day on Dec 9, indicating non-exercise physiological stress?",
        data="20,942 cached 2-second Pixel Watch HR samples from 2026-12-09 paired with logged cycling workout (17:46–18:31 EST).",
        method="Masks out workout windows (±5 min buffer), establishes an overnight sleep HR baseline, and detects the top 15-minute non-workout stress windows.",
        interpretation=(
            "After masking the 45-min evening ride, daytime non-workout stress peaked between 15:08–15:22 (mean 78 bpm, +27.8 bpm above sleep baseline) "
            "and 12:41–12:55 (76.9 bpm), showing how 2-second HR pinpoints workday sympathetic arousal."
        ),
    ),
    "analyze_hr_today": ModuleExplanation(
        question="What did my latest full day's high-resolution 2-second heart-rate profile, workout load, and peak stress windows look like?",
        data="33,365 cached 2-second Pixel Watch HR samples from the most recent complete cached day (2026-12-22) + Garmin/WHOOP workout logs.",
        method="Aggregates 2-second samples to 1-minute and hourly percentiles (p10/mean/p90) and identifies peak 1-min, 5-min, and 15-min windows above sleep RHR.",
        interpretation=(
            "Captures the full 45-minute run cleanly (peak 1-min HR 170 bpm, max 172 bpm, avg 156–161 bpm) alongside quiet daytime recovery bands, "
            "giving a granular autonomic view of exercise vs. resting tone."
        ),
    ),
    "analyze_post_run_hrr": ModuleExplanation(
        question="How quickly does my heart rate drop 1 minute and 2 minutes after finishing a run (Heart Rate Recovery — a key cardiovascular fitness marker)?",
        data="Recent 2025–2026 Garmin runs matched against 2-second Pixel Watch HR windows immediately after run end.",
        method="Computes aerobic cardiac drift during each run plus exact 60-second (HRR-60) and 120-second (HRR-120) heart-rate drop post-finish.",
        interpretation=(
            "Tracks cardiovascular recovery speed (e.g., 16–25 bpm drop at 120s on brisk efforts vs. slower cooldowns after high-drift runs of 7–8.5% cardiac drift), "
            "offering a sensitive marker of aerobic conditioning and heat/fatigue load."
        ),
    ),
    "run_nutrition_5way": ModuleExplanation(
        question="How do calories, macros, sodium, fiber, and late-night eating relate to next-night sleep duration and next-day WHOOP recovery?",
        data="186–192 matched nutrition + WHOOP days (127 Macroscope + 65 Google Health nutrition days).",
        method="Runs a 5-way analytics suite: sleep/recovery correlations, late-eating (>8 PM) comparisons, macro ratios, meal-pattern clusters, and outlier days.",
        interpretation=(
            "Adequate daily energy and carbohydrate intake correlate modestly and positively with longer next-night sleep (kcal r = +0.199, p = 0.0065; "
            "carbs r = +0.199, p = 0.0064; protein r = +0.174, p = 0.0175), indicating that severe under-fueling can shorten sleep."
        ),
    ),
    "run_pixel_2s_6models": ModuleExplanation(
        question="What hidden autonomic patterns live inside 463k+ 2-second heart-rate samples (micro-kinetics of stress spikes, cooldown slopes, and jitter)?",
        data="Multi-day 2-second Pixel Watch HR streams (latest 7-day window in health.db / Google Health).",
        method="Runs 6 high-frequency signal/ML models: non-workout spike detection (>74.5 bpm threshold), spike rise-rate & cooldown-slope clustering, beat-to-beat jitter, and circadian decomposition.",
        interpretation=(
            "Detected 22 non-workout daytime spikes clustering cleanly into two physiological signatures: gradual moderate arousal (+1.93 bpm/s rise, −1.02 bpm/min cooldown) "
            "vs. sharper sympathetic surges (+2.79 bpm/s rise, faster −1.49 bpm/min recovery)."
        ),
    ),
    "run_optimal_meal_playbook": ModuleExplanation(
        question="Which exact meals from my own history score highest across protein density, fiber, low sodium, glycemic stability, and next-morning recovery?",
        data="617 Macroscope logged meals (70 directly paired with Dexcom Stelo CGM windows + next-day WHOOP recovery/RHR).",
        method="Computes a 0–100 composite Meal Health Score combining protein-per-kcal, fiber density, sodium moderation, CGM peak spike penalty, and next-day recovery delta, then ranks the top repeatable winners per meal slot.",
        interpretation=(
            "Mean meal score is 52.6 (top decile ≥68.8). Your highest-scoring repeatable blueprint: Breakfast — Chobani protein yogurt + berries (78.5; 335 kcal, 28g protein, 7g fiber, 350 mg Na); "
            "Lunch — seasoned home-cooked chicken bowl (82.8; 495 kcal, 44g P, 11g fiber) or pan-seared salmon (80.4); Dinner — seared salmon + complex carbs (80.0; 34g P, 490 mg Na); "
            "Snack — chocolate protein shake (82.6; 25g P, 250 mg Na, only +4.7 mg/dL CGM spike)."
        ),
    ),
    "run_race_time_predictor": ModuleExplanation(
        question="Based on 1,009 Garmin runs and my Blended VO2 Max (50.4 / Peak 53.0), what is my lactate threshold pace and true 5K–Marathon race potential?",
        data="1,009 qualifying Garmin runs totaling 5,106.5 miles (2020–2026) paired with Garmin & Pixel VO2 Max history and heart-rate zones.",
        method="Estimates aerobic Lactate Threshold (LT) pace from pace-vs-HR efficiency curves, computes Daniels VDOT race equivalents at current (50.4) and peak (53.0) VO2 Max, and compares them against observed training PRs.",
        interpretation=(
            "Estimated Lactate Threshold pace is 8:44/mi. At your current Blended VO2 Max (50.4), Daniels VDOT aerobic potential is 19:48 5K (6:22/mi), 41:03 10K, 1:30:53 Half, and 3:09:23 Marathon "
            "(climbing to 18:58 5K / 1:27:01 Half / 3:01:31 Marathon at your Peak VO2 of 53.0). Comparing against observed training PRs (24:01 5K, 48:07 10K, 1:46:52 Half) "
            "confirms substantial aerobic ceiling headroom if you ever target a dedicated race-pace speed block."
        ),
    ),
    "run_sensor_calibration_audit": ModuleExplanation(
        question="How closely do WHOOP, Garmin, and Pixel Watch agree on the exact same days — and why did Pixel VO2 (52.6) recently look higher than Garmin (48.2)?",
        data="Same-day overlapping observations across all three wearables: VO2 Max (n = 17 exact shared days), RHR (n = 1,125 days), HRV (n = 458 days), and Steps (n = 35 days).",
        method="Bland-Altman agreement analysis computing Pearson correlation (r), mean bias, Mean Absolute Error (MAE), and 95% limits of agreement between each wearable pair.",
        interpretation=(
            "Major discovery: On exact same-day overlaps (n = 17), Garmin and Pixel VO2 Max agree remarkably closely (r = +0.808, p = 8.6e-5, bias +0.05, MAE = 0.19)! "
            "The apparent gap between latest Pixel (52.6) and Garmin (48.2) is purely a timestamp artifact: Pixel last recorded VO2 on Oct 6 at peak late-summer fitness, while Garmin updated Dec 5 after lower late-autumn mileage. "
            "Across autonomic metrics, WHOOP reads −1.88 bpm lower RHR (r = 0.634) and +10.34 ms higher HRV than Pixel Watch, while Pixel logs +3,072 more daily steps than Garmin (r = 0.924) due to 24/7 wrist wear."
        ),
    ),
    "run_workout_timing_optimizer": ModuleExplanation(
        question="What time of day is best for me to run or exercise — both for in-run speed/efficiency and for next-morning recovery and sleep?",
        data="984 qualifying Garmin runs (local America/New_York time) and 1,142 WHOOP workout days paired with next-morning recovery, RHR, HRV, Deep sleep, and REM sleep.",
        method="Compares raw and summer-heat Aerobic Efficiency Factor (speed/HR) across 6 local time windows, then runs heteroskedasticity-robust (HC3) OLS controlling for distance, pace, HR, workout strain, duration, sport type, day-of-week fixed effects, season, and baseline readiness.",
        interpretation=(
            "Your in-run speed and efficiency are remarkably steady from 6 AM to 8 PM (controlled pace differs by only ±2–6 sec/mi, p > 0.30), with Morning (<12 PM) winning in summer heat (EF 1.122 vs 1.072 midday) and recent 2025–2026 runs (9:34/mi). "
            "However, later workouts impose a clear, statistically significant overnight recovery tax across both weekdays and weekends: every +1 hour later raises next-morning RHR by +0.072 bpm (p = 0.0010; +0.097 bpm/hr on run days, p = 0.0014) and lowers HRV by −0.234 ms (p = 0.011). "
            "Identical afternoon runs (3–6 PM) raise next-day RHR +1.24 bpm (p = 0.0005) and drop HRV −3.25 ms (p = 0.011) vs. morning runs, while 8 PM+ workouts hit everything at once (−5.40% recovery, +1.67 bpm run RHR, +16.5 sec/mi slower pace, −10.5 min REM). Best window: Morning (6–12) or Midday (12–3); hard cutoff: 8 PM."
        ),
    ),
    "run_body_composition_performance": ModuleExplanation(
        question="What is your optimal weight and body-fat sweet spot for VO2 Max, running pace, efficiency, and autonomic recovery?",
        data="115 observed weight days (2015–2026, range 178.0–197.3 lb, latest 185.3 lb) and 91 body-fat days (2019–2026, latest 13.9%) merged with Garmin VO2 Max, 246 Garmin runs, and WHOOP daily recovery.",
        method="Interpolates body composition within 45-day windows, fits HR-controlled HC3 OLS for pace per pound and VO2 Max sensitivity, and compares physiological sweet spots across 5 weight tiers.",
        interpretation=(
            "You already sit right inside your optimal lean window (latest 185.3 lb, 13.9% body fat): 183–189 lb delivers your highest HRV (146.0 ms at 186–189 lb), lowest RHR (36.7 bpm), and peak Running Efficiency (EF 1.125 at 183–186 lb). "
            "Within your lean range, small weight fluctuations have no meaningful penalty on VO2 Max (r = −0.061, p = 0.42) or HR-controlled pace (+1.12 sec/mi per lb, p = 0.49). "
            "Honest data caveat: raw historical body-fat % shows an artificial positive correlation with VO2 Max due to an older scale calibration era (~27% vs. 13.9% modern smart scale)."
        ),
    ),
    "run_training_zone_distribution": ModuleExplanation(
        question="How do Garmin HR Zones 1–5 compare to your true physiological zones, which zone drives forward VO2 Max gains, and how does the optimal mix shift from 15 mi/wk up to 25+, 30+, 35+, and 40+ mi/wk?",
        data="1,013 Garmin runs (800.7 hours) with HR Zones 1–5 and 558 runs with Running Power Zones 1–5, linked to forward 28-day VO2 Max changes (n=263 weeks) and single-run WHOOP recovery across mileage tiers (<12 through 40+ mi/wk).",
        method="Maps personal Garmin HR/pace bands against Karvonen %HRR (RHR ~40, Max ~185), fits reverse-causality-free forward 28-day ΔVO2 OLS holding baseline VO2 constant, compares single-run next-morning recovery cost, and stratifies by weekly mileage (<12, 12–18, 18–25, 25+, 30+, 35+, and 40+ peak weeks).",
        interpretation=(
            "Because your elite 40 bpm RHR widens your Heart Rate Reserve, Garmin's default %MaxHR labels your steady aerobic sweet spot (148–158 bpm, 9:35–9:49/mi) as 'Zone 3' — even though Power Zones rate 50.5% of the same runs as Easy and single Z3 runs cost virtually identical next-day RHR (+0.95 vs +0.80 bpm) to Z2. "
            "Removing reverse causality, Garmin Z3 is your #1 forward VO2 Max driver (+0.137 VO2 pts/hr, p < 0.0001). "
            "Mileage changes the optimal mix dramatically: at ~15 mi/wk (12–18), slow Z1–Z2 alone is under-stimulating (VO2 46.2 vs 49.9 on Z3-centered blocks). Above 18–25+ mi/wk, VO2 breaks 50+ (50.2 at 25+, 50.8 at 30+, 52.0 at 35+, 51.5 on 40+ peak weeks) AND recovery rises to 70–80% because your Hard Z4–Z5 share naturally drops to ~10–14% (keeping 86–90% Easy + Steady Z3)."
        ),
    ),
    "run_treadmill_hills_biomechanics": ModuleExplanation(
        question="How does treadmill running compare to outdoor running on cadence, ground contact time, efficiency, and recovery — and how much do hills slow you down?",
        data="758 outdoor runs and 241 treadmill runs from Garmin (545 with full GCT, cadence, stride, vertical oscillation, and power) plus 755 outdoor runs with elevation gain and Grade-Adjusted Pace (GAP).",
        method="Welch t-tests and HR+distance-controlled HC3 OLS comparing Treadmill vs. Outdoor biomechanics, plus elevation-gain regression and flat/rolling/hilly/steep tier comparisons.",
        interpretation=(
            "Hotel and gym treadmill runs are 100% legitimate aerobic training: controlling for HR and distance, treadmill running produces identical aerobic efficiency (EF 1.10 vs. 1.10), higher cadence (+2.27 spm, p < 0.0001), shorter ground contact time (−3.9 ms, p = 0.001), and −2.5 bpm lower average HR (p < 0.0001), with slightly more vertical bounce (+0.54 cm). "
            "On outdoor hills, every +100 ft/mi of elevation gain slows HR-controlled pace by +52.3 sec/mi (p < 0.0001) and lowers cadence from 163.3 spm (flat) to 152.0 spm (steep 110+ ft/mi)."
        ),
    ),
    "run_overnight_spo2_biometrics": ModuleExplanation(
        question="How stable is your overnight blood oxygen (SpO2), breathing rate, and skin temperature — and what triggers spikes or dips?",
        data="25,915 high-resolution overnight Pixel Watch SpO2 readings (74 nights, Oct–Dec 2026) paired with 1,528 nights of WHOOP SpO2, Respiratory Rate, Skin Temperature, and 1,089 journaled nights.",
        method="Computes nightly Pixel SpO2 distributions (<92% and <90% dip percentages, 5th percentile) and cross-sensor agreement with WHOOP, then fits HC3 OLS on WHOOP breathing rate, skin temp, and SpO2 across alcohol, late meals, high strain, stress, and illness.",
        interpretation=(
            "Overnight oxygenation is very healthy: Pixel Watch averages 94.80% (only 0.52% of time <90%, 3.70% <92%, nightly P05 = 92.43%) and WHOOP averages 96.19% (±1.29%). "
            "Cross-sensor note: Pixel reads 1.66% lower than WHOOP with near-zero night-to-night correlation (r = +0.009), showing minor daily wrist-SpO2 jiggles are mostly optical noise. "
            "By contrast, WHOOP Respiratory Rate and Skin Temp are crisp physiological signals: late meals are the #1 breathing-rate trigger (+0.364 rpm, p < 0.0001), followed by high strain (+0.138 rpm, p < 0.0001), while illness cleanly spikes Skin Temp (+0.142°C, p = 0.021)."
        ),
    ),

    # ==================== PREDICTIVE ML, RL, DL & GRAPH AI (17) ====================
    "train_shap_models": ModuleExplanation(
        question="How accurately can XGBoost predict 6 key health targets out-of-sample, and which features matter most via SHAP?",
        data="Full longitudinal panel (1,511 WHOOP days, 2,819 VO2 Max days, 126 recent Garmin runs).",
        method="Leak-free 5-fold TimeSeriesSplit XGBoost models + TreeSHAP beeswarm/dependence plots for Pre-Run Pace, Next-Day Recovery, 14d VO2 Max, Restorative Sleep, Latent Peak Regime, and 7d Weight Delta.",
        interpretation=(
            "14-day VO2 Max is strongly predictable (CV R² = 0.702, MAE = 1.02 pts) and Pre-Run Pace is moderately predictable (CV R² = 0.337, MAE = 0.54 min/mi). "
            "Honest negative result: raw Next-Day Recovery % (R² = −0.051, MAE = 12.6%) and Restorative Sleep % (R² = −0.130) have high night-to-night biological noise, "
            "which is why binary spike detection and causal estimators are more actionable."
        ),
    ),
    "run_classic_stats_ml_and_rag": ModuleExplanation(
        question="What do classical hierarchical statistics (MixedLM), regularized linear models (Lasso/ElasticNet), anomaly detectors, and a lightweight meal RAG reveal?",
        data="1,526 WHOOP days across 17 Year-Quarter eras + Macroscope meal logs.",
        method="Fits a Mixed-Effects Linear Model (random intercept per Year-Quarter), LassoCV/ElasticNetCV, LightGBM, permutation tests, Isolation Forest/LOF outlier detection, and TF-IDF+LSA meal search.",
        interpretation=(
            "Accounting for seasonal/yearly baseline shifts via random intercepts confirms HRV is the dominant within-quarter recovery driver (+3.06 ms standardized effect, p = 6.0e-23), "
            "while outlier detectors flag illness/travel days automatically."
        ),
    ),
    "run_classic_9_ds_cs_suite": ModuleExplanation(
        question="What are the underlying dimensions, frequency cycles, and abrupt regime changepoints in 4+ years of daily biometrics?",
        data="1,527 WHOOP daily records (2022–2026).",
        method="Runs 9 classic DS/signal-processing algorithms: PCA/SVD, FFT spectral analysis, Kalman smoothing, changepoint detection, spectral clustering, and graph centrality.",
        interpretation=(
            "Just 3 PCA components explain 63.4% of all daily biometric variation: PC1 (28.5%) is 'Autonomic Readiness' (Recovery +0.55, HRV +0.52, RHR −0.46), "
            "and PC2 (19.4%) is 'Sleep Architecture' (Sleep +0.54, REM +0.50, Deep +0.46). Peak fitness (Sep–Oct 2026) sits at PC1 = +0.80 (RHR 37.0, HRV 146.5)."
        ),
    ),
    "run_ml_suite": ModuleExplanation(
        question="Can Fitted Q-Iteration (Offline RL), Diet NLP topic modeling, and the Banister Fitness-Fatigue model optimize training decisions?",
        data="1,499 daily state-action-reward transitions from WHOOP + Macroscope meal logs.",
        method="Trains Fitted Q-Iteration (FQI) to compare RL policy value vs. historical behavior, TF-IDF+NMF to discover recurring diet topics, and Banister impulse-response fitness/fatigue curves.",
        interpretation=(
            "The FQI RL policy raises expected multi-day Q-value from 1.96 (observed behavior) to 2.27 (+16% improvement) across every recovery zone — "
            "especially on Red days (obs Q = 3.53 → RL Q = 4.30), favoring Moderate/Strength (8–12 strain) over pushing hard."
        ),
    ),
    "run_abm_simulation": ModuleExplanation(
        question="If we simulate 200 digital twins of your body over 90 days, which of 4 habit strategies produces the best VO2 Max, weight, and Green recovery rate?",
        data="Transition dynamics and noise calibrated directly from your historical health.db.",
        method="Agent-Based Model (ABM) running 200 stochastic agents across 4 strategies: (A) Alternating Pro, (B) Back-to-Back + High Sodium, (C) Bike + Strength, and (D) Current Baseline.",
        interpretation=(
            "Strategy C (Bike + Strength) maximizes Green days (69.9% vs. 52.1% baseline). Strategy A (Alternating Pro) delivers the best all-around composite "
            "(48.9 VO2 Max, 170 lbs, 59.7% Green, 0.0 Red days), whereas Strategy B (Back-to-Back + High Sodium) tanks Green days to 39.1%."
        ),
    ),
    "run_final_models": ModuleExplanation(
        question="What smooth long-term trends (with uncertainty bands) and hidden multi-day physiological states exist in your weight, VO2 Max, and WHOOP history?",
        data="85 weight measurements, 115 VO2 Max points, and 1,511 WHOOP daily rows.",
        method="Fits RBF+WhiteKernel Gaussian Processes (GP) for Weight & VO2 Max forecasting, a 4-state Gaussian Hidden Markov Model (HMM), and physics-informed/symbolic models.",
        interpretation=(
            "Weight GP learns a 32.7-day smooth length-scale (14d forecast ≈ 186 lbs). The 4-state HMM cleanly separates 'Peak Fitness' (310d: RHR 38.5, HRV 148, Rec 82.5%), "
            "'Solid Base' (504d: RHR 38.9, HRV 147, Rec 81.7% at 13.8 strain), and 'High-Load / Yellow' (575d: RHR 41.1, HRV 135, Rec 61.5%)."
        ),
    ),
    "run_graph_suite": ModuleExplanation(
        question="How does the correlation web connecting your biometrics change across fitness eras (Winter vs. Peak vs. Recent 2026)?",
        data="Era-sliced 2026 daily panels (Winter n = 59, Peak Aug–Sep n = 61, Recent Nov–Dec n = 52) plus meal logs.",
        method="Builds dynamic correlation networks (Fiedler algebraic connectivity λ₂ & density), Graphical Lasso sparse inverse-covariance MST, Node2Vec embeddings, and a PyTorch Meal Graph Transformer.",
        interpretation=(
            "During Peak Fitness (Aug–Sep 2026), autonomic coupling tightens dramatically: Recovery↔HRV hits +0.92, Recovery↔RHR −0.75, and RHR↔HRV −0.71. "
            "Higher network density in Nov–Dec (0.31 vs. 0.22) flags broader cross-metric coupling during high-stress/recovery periods."
        ),
    ),
    "run_rl_suite": ModuleExplanation(
        question="What daily workout strain policy do 5 different Offline Reinforcement Learning algorithms recommend for Green, Yellow, and Red mornings?",
        data="1,499 daily WHOOP/Garmin state transitions (actions: Rest <8, Mod/Lift 8–12, Aerobic 12–14.5, Hard 14.5+).",
        method="Benchmarks Conservative Q-Learning (CQL), Constrained Safe RL (CMDP with Red-day safety penalty), 7-Day Model-Based MPC, Thompson Sampling, and Contextual Bandits.",
        interpretation=(
            "Safe CMDP cleanly differentiates by readiness: on Yellow mornings it recommends Rest (<8, 37%) or controlled Aerobic (36%), and on Red mornings it allocates "
            "88% of probability mass to Rest or Moderate/Lift while avoiding Hard (14.5+) sessions."
        ),
    ),
    "run_rnn_suite": ModuleExplanation(
        question="Can multi-day sequence neural networks (RNN, GRU, LSTM) predict next-day Yellow/Red drops or ≥2 bpm RHR spikes better than single-day snapshots?",
        data="14-day stationary rolling-delta sequences across 1,500+ WHOOP days.",
        method="Benchmarks Vanilla RNN, GRU, and Delta-LSTM classifiers on two tasks — Next-Day Yellow/Red Recovery and Next-Day RHR Spike (+2 bpm) — plus an LSTM Autoencoder for 7-day anomaly detection.",
        interpretation=(
            "Sequence models are genuinely strong at warning of next-day RHR spikes (RNN ROC-AUC = 0.807, GRU ROC-AUC = 0.801, 74.2% accuracy), "
            "while next-day Yellow/Red classification is harder (GRU ROC-AUC = 0.659) — making RHR-spike probability the sharpest early warning signal."
        ),
    ),
    "run_9_models": ModuleExplanation(
        question="How do Conformal Prediction intervals, Inverse RL, CausalImpact, Mini-RAG, LSTM, and 3 Graph Neural Networks perform side-by-side?",
        data="Full daily WHOOP/Garmin panel (1,036–2,819 rows) and Macroscope nutrition text.",
        method="Benchmarks 6 advanced ML/AI methods + 3 GNNs on VO2 Max intervals, implicit human pacing weights (Inverse RL), cycling RHR impact, and clean-protein meal retrieval.",
        interpretation=(
            "Conformal Prediction delivers tightly calibrated 90% VO2 Max bands (±1.12 pts half-width, 87.9% empirical coverage, MAE = 0.674). "
            "Inverse RL reveals your actual historical training habit is driven strongly by recent 3-day momentum (weight +1.12) while naturally backing off when RHR spikes (−0.302)."
        ),
    ),
    "run_remaining_5": ModuleExplanation(
        question="How do physiological shocks propagate over 1–7 days (VAR Impulse Response), and can 1D-CNN/TCN and 2D VAE manifolds map your health state?",
        data="1,488–1,511 WHOOP daily rows across strain, sleep, RHR, HRV, and recovery.",
        method="Fits Vector Autoregression with Impulse Response Functions (VAR+IRF), a 1D Temporal Convolutional Network (TCN), a 2D Variational Autoencoder (VAE) latent map, DTW clustering, and Quantile XGBoost.",
        interpretation=(
            "The 1D-CNN/TCN confirms strong next-day RHR spike detection (ROC-AUC = 0.700), while the 2D VAE compresses multi-metric days into a 2D health map "
            "that visually separates stressed/elevated-RHR days (e.g., Dec 6: RHR 45, Rec 54% at z2 = −2.04) from your green baseline cluster."
        ),
    ),
    "run_genai_5": ModuleExplanation(
        question="Can Generative AI models (TimeGAN & Conditional Diffusion) synthesize realistic 14-day health sequences and probabilistic 5-day forecasts?",
        data="1,499–1,501 multi-day WHOOP sequences (strain, sleep, deep sleep, HRV, RHR, recovery).",
        method="Trains 5 generative architectures including TimeGAN (500 synthetic 14d sequences) and Conditional Diffusion (probabilistic 5-day forward trajectories evaluated via MAE, p10–p90 coverage, and CRPS).",
        interpretation=(
            "Conditional Diffusion generates well-calibrated 5-day probabilistic recovery forecasts (median MAE = 12.3%, 71.7% p10–p90 interval coverage, CRPS = 8.39). "
            "Honest diagnostic on TimeGAN: it preserves cross-feature correlations well (Frobenius err = 0.68) but over-smooths day-to-day autocorrelation (lag-1 ACF 0.98 vs. 0.19 real)."
        ),
    ),
    "run_deep_analytics_4": ModuleExplanation(
        question="What do deep cross-stream analyses of intraday HR stress spikes and Macroscope dinner timing/sodium/calories reveal?",
        data="64,944 recent 2-second HR samples (Dec 21–23) + 136 matched Macroscope nutrition days (94 after-8pm vs. 42 before-8pm).",
        method="Combines high-res non-workout HR spike detection with standardized controlled regressions (+1 SD effect on next-morning RHR and HRV).",
        interpretation=(
            "Non-workout daytime HR averages 59.3 bpm (spike threshold 75.2 bpm). Controlling for other factors across 136 Macroscope days, "
            "higher dinner sodium (+0.41 bpm RHR, −1.41 ms HRV per +1 SD) and higher total calories (+0.46 bpm RHR, −1.06 ms HRV) weigh more heavily on next-morning autonomic tone than meal clock-time alone."
        ),
    ),
    "run_5_extra_analytics": ModuleExplanation(
        question="Which exact individual meals caused your biggest CGM glucose spikes vs. your flattest, best-tolerated ≥25g-carb meals?",
        data="All CGM-paired Macroscope meals with pre-meal baseline (bg0), peak BG, delta peak, and iAUC.",
        method="Ranks individual meals by Peak ΔBG and iAUC, separating top spikers from high-carb flat-response meals, plus 4 extended cross-modal breakdowns.",
        interpretation=(
            "Biggest individual spikes hit +72 to +93 mg/dL (e.g., Chicken Pancit Bihon noodles: +80 mg/dL, iAUC 5,293; Mandarin + Orange Juice: +72.5 mg/dL; "
            "large 320g+ carb lunches: +84 mg/dL). By contrast, fat/protein-buffered snacks (roasted nuts/trail mix, moderate breakfasts) stayed completely flat (−3 to −20 mg/dL)."
        ),
    ),
    "run_7_frontier_ds": ModuleExplanation(
        question="What do frontier research methods — Topological Data Analysis (TDA Mapper), Neural ODEs, Wavelets, and NOTEARS Causal Discovery — uncover?",
        data="1,512 WHOOP daily rows and 779 intraday 5-minute points.",
        method="Runs TDA Mapper (shape of physiological space), continuous-time Neural ODEs (6-day forecasting), Wavelet/Sample Entropy, NOTEARS acyclic causal graph discovery, Inverse RL, and FPCA/CP Tensor decomposition.",
        interpretation=(
            "NOTEARS automatically rediscovers the exact physiological causal chain from raw data without being told biology: HRV → Recovery (+0.692), HRV → RHR (−0.466), "
            "and Sleep → Deep Sleep (+0.309). Neural ODE tracks 6-day continuous RHR within 1.73 bpm MAE and HRV within 7.5 ms MAE, while Wavelet analysis confirms the dominant 24-hour (1,440-min) circadian cycle."
        ),
    ),
    "run_sota_suite": ModuleExplanation(
        question="How do modern foundation models (Amazon Chronos zero-shot forecasting, Sentence-Transformer RAG, EconML CausalForest, and TabPFN) perform on personal health data?",
        data="WHOOP RHR history (210 days), Macroscope meal descriptions, Garmin runs, and daily panels.",
        method="Evaluates Chronos-T5-Tiny zero-shot 30-day RHR backtest + 14-day forecast, MiniLM Sentence-Transformer semantic meal search, EconML CausalForestDML, and TabPFN (if licensed).",
        interpretation=(
            "Chronos zero-shot forecasts 14-day forward RHR at a 41 bpm median (30d backtest MAE = 3.95 bpm; wider uncertainty during late-2026 regime shifts), "
            "Sentence-Transformer RAG accurately retrieves 'high protein homemade dinner low sodium' meals by semantic meaning (sim = 0.613), and EconML plots heterogeneous causal trees. "
            "(Note: TabPFN v2.5+ requires a one-time HuggingFace license acceptance and reports that cleanly without interrupting the suite.)"
        ),
    ),
    "run_illness_early_warning": ModuleExplanation(
        question="Can subtle shifts in RHR, HRV, respiratory rate, skin temperature, and recovery warn of approaching illness 24–48 hours before symptoms hit?",
        data="1,528 WHOOP daily records + 1,036 WHOOP Journal days containing 66 logged sick days across 18 distinct illness onset episodes.",
        method="Computes z-scored biomarker deviations vs. rolling 21-day personal baselines, aligns an event-study cascade around Day 0 onset, and benchmarks time-series cross-validated Gradient Boosting and Logistic Regression classifiers.",
        interpretation=(
            "Same-day illness detection reaches ROC-AUC = 0.725 (Gradient Boosting; LogReg = 0.716), revealing a clear physiological cascade: Healthy baseline (72.0% recovery) → Day −1 (70.2%) → "
            "Day 0 onset (+0.47 bpm RHR, −2.36 ms HRV, 67.2% rec) → Day +1 (+1.36 bpm RHR, −5.53 ms HRV, 62.9% rec). Live Dec 23, 2026 status is healthy: 70% recovery, 40 bpm RHR, 134.1 ms HRV, "
            "Illness Risk = 26.5% (LOW). Honest caveat: 24h–48h pre-symptom onset AUC is modest (0.569–0.581 across 7–16 episodes), so treat this as a same-day / early-onset triage gauge rather than a crystal ball."
        ),
    ),
    "run_seasonality_and_slump_fingerprint": ModuleExplanation(
        question="What is your annual seasonal biological rhythm (summer heat vs. spring/fall peak vs. winter), and what early warning signs appear before past fatigue slumps?",
        data="1,528 WHOOP days and 749 outdoor Garmin runs across 2020–2026, grouped by calendar month, season, year, and 15 distinct RHR-surge fatigue slumps.",
        method="Computes monthly/seasonal means and Welch tests for summer heat penalty, tracks multi-year efficiency and RHR evolution, and aligns a 29-day (−14d to +14d) lead-in and comeback curve around every 7d RHR surge ≥ +1.8 bpm above 28d baseline.",
        interpretation=(
            "Your peak outdoor running efficiency hits in Spring (May peak: EF 1.126, 9:25/mi) while November is your toughest efficiency month (EF 1.062). "
            "Summer heat slows outdoor pace by +12.3 sec/mi vs. Fall (9:49/mi vs. 9:36/mi), yet Summer actually brings your lowest resting HR (38.8 bpm) and highest HRV (142.6 ms), whereas Winter has your highest RHR (41.3 bpm) and lowest HRV (138.8 ms). "
            "Across 15 distinct fatigue slumps, a clear 6-day lead-in warning appears — Recovery slides from 73.3% to 62.3% while sleep drops from 7.11h to 6.88h — and full rebound takes 7–14 days."
        ),
    ),
}
