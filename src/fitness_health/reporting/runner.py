"""Automated analysis registry and parallel execution runner."""

from __future__ import annotations

import concurrent.futures
import importlib.util
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from fitness_health.config import Settings, get_settings
from fitness_health.output_store import OutputStore, RunRecord, extract_highlights


@dataclass(frozen=True)
class AnalysisSpec:
    domain: str
    name: str
    title: str
    description: str
    tier: str = "core"  # core | extended | snapshot | optional_dep
    timeout_sec: int = 300
    required_packages: tuple[str, ...] = ()
    extra_args: tuple[str, ...] = ()

    @property
    def analysis_id(self) -> str:
        return f"{self.domain}.{self.name}"

    @property
    def module(self) -> str:
        return f"fitness_health.{self.domain}.{self.name}"


ANALYSIS_REGISTRY: list[AnalysisSpec] = [
    # --- Reporting ---
    AnalysisSpec(
        "reporting", "daily_brief", "Daily Health Brief",
        "Chart-backed Markdown & HTML daily readiness, training load, and recovery brief.",
        tier="core", extra_args=("--no-email",),
    ),
    # --- Causal Inference ---
    AnalysisSpec(
        "causal", "run_rdd_analysis", "Regression Discontinuity Design (RDD)",
        "Quasi-experimental RDD around sleep, strain, and habit thresholds.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_cycling_cadence_causal", "Cycling -> Running Cadence Causal Analysis",
        "Estimates causal effect of cycling cross-training on running cadence.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_cycling_synthetic_control", "Cycling Synthetic Control & Counterfactuals",
        "Constructs synthetic counterfactuals for cycling volume impact on aerobic performance.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_causal_impact_cycling", "CausalImpact Structural Time-Series (Cycling)",
        "Bayesian structural time-series intervention analysis of cycling blocks.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_advanced_causal", "Advanced 5-Method Causal Suite",
        "XGBoost DML, Difference-in-Differences, Dose-Response, Mediation, and Sleep-Extension.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_bayesian_causal", "Bayesian Causal Inference",
        "Posterior credible intervals for key training and recovery interventions.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_causal_uplift", "Causal Uplift Modeling (T/X/R-Learner)",
        "Heterogeneous treatment effect estimation with Qini/Gini uplift curves.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_cox_model", "Cox Proportional Hazards Survival Model",
        "Time-varying survival analysis of Green-Recovery streaks.",
        tier="core", required_packages=("lifelines",),
    ),
    AnalysisSpec(
        "causal", "run_journal_causal", "WHOOP Journal AIPW / DML Causal Analysis",
        "5-fold cross-fitted doubly robust causal effects across 95k WHOOP journal entries.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_journal_causal_suite5", "WHOOP Journal 5-Method Deep Causal Suite",
        "Five complementary causal estimators on WHOOP journal habits and recovery.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_journal_3_4_5", "WHOOP Journal Deep-Dive (Parts 3-5)",
        "Interaction, lag, and dose-response analysis of lifestyle behaviors.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_glucose_causal", "Blood Glucose Causal Inference Suite",
        "Causal drivers of Dexcom Stelo CGM levels across meals, activity, and sleep.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_sleep_architecture_causal", "Deep & REM Sleep Architecture Causal Optimizer",
        "5-fold cross-fitted AIPW causal effects of habits, exercise, and consistency on Deep vs. REM sleep.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_travel_impact", "Travel, Jet-Lag & Timezone-Shift Causal Impact",
        "Year-FE controlled travel effects + Eastbound (+6h/+8h), Westbound (-3h), Return-Home, and April 2024 Spain event studies.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_bedroom_habits_causal", "Bedroom & Micro-Habits Causal Audit",
        "Year-FE + confounder-controlled causal effects of cat in bedroom, shared bed, sleep noise, morning sunlight, hot shower, stretching, outdoors, and social media.",
        tier="core",
    ),
    AnalysisSpec(
        "causal", "run_alcohol_caffeine_playbook", "Alcohol & Caffeine Damage-Control Playbook",
        "Controlled alcohol/caffeine effects, drinking-night damage-control mitigators (hydration, no late meal, vacation), and running EF impact.",
        tier="core",
    ),
    # --- Marketing Mix Modeling (MMM) ---
    AnalysisSpec(
        "mmm", "run_health_mmm", "Health Marketing Mix Model (Ridge + Hill)",
        "Geometric adstock carryover, Hill diminishing returns, and SLSQP training budget optimizer.",
        tier="core",
    ),
    AnalysisSpec(
        "mmm", "run_bayesian_mmm_comparison", "Bayesian Non-Negative MMM vs. Ridge MMM",
        "HalfNormal non-negative MAP estimation with bootstrap credible intervals.",
        tier="core",
    ),
    AnalysisSpec(
        "mmm", "run_pymc_marketing_mmm", "PyMC-Marketing Full NUTS MCMC MMM",
        "Full Bayesian MCMC Marketing Mix Model via PyMC-Marketing.",
        tier="optional_dep", required_packages=("pymc_marketing", "arviz"), timeout_sec=600,
    ),
    # --- Glucose / CGM ---
    AnalysisSpec(
        "glucose", "run_cgm_analysis", "Dexcom Stelo CGM Comprehensive Analysis",
        "TIR, GMI, glycemic variability, diurnal patterns, and multi-day CGM cross-analysis.",
        tier="core",
    ),
    AnalysisSpec(
        "glucose", "run_cgm_diet_corr", "CGM vs. Macroscope Diet Correlation",
        "Meal-level postprandial glucose spikes vs. carbs, fiber, protein, and timing.",
        tier="core",
    ),
    AnalysisSpec(
        "glucose", "run_cgm_performance_metrics", "Glucose vs. Running & Physiological Performance",
        "How glycemic stability impacts running pace, HR efficiency, and next-day recovery.",
        tier="core",
    ),
    AnalysisSpec(
        "glucose", "run_glucose_ml_predictor", "Non-Invasive Glucose ML Predictor",
        "Predicts blood glucose from multi-wearable physiology without invasive sensors.",
        tier="core",
    ),
    AnalysisSpec(
        "glucose", "run_glucose_shap", "Glucose SHAP Explainability & Interactions",
        "SHAP beeswarm, dependence scatters, and exact feature interaction values for glucose.",
        tier="core",
    ),
    AnalysisSpec(
        "glucose", "run_2s_hr_glucose_model", "5-Minute Non-Invasive Glucose from 2s Pixel HR",
        "High-frequency autonomic HR features predicting 5-minute CGM readings.",
        tier="core",
    ),
    AnalysisSpec(
        "glucose", "run_glucofm_style_model", "GlucoFM-Style Dual-Stream CGM Foundation Model",
        "Dual-stream state + meal/exercise event transformer/GBDT architecture.",
        tier="extended", required_packages=("torch",),
    ),
    AnalysisSpec(
        "glucose", "run_multimodal_glucose_dl", "Multi-Modal Glucose Deep Learning Benchmark",
        "End-to-end benchmark of tabular and neural models across wearable + diet streams.",
        tier="extended", required_packages=("torch",), timeout_sec=600,
    ),
    AnalysisSpec(
        "glucose", "run_advanced_6_glucose_ai", "Advanced 6-Model Glucose AI Suite",
        "Six specialized glycemic AI architectures benchmarked on out-of-fold CGM.",
        tier="extended", required_packages=("torch",),
    ),
    AnalysisSpec(
        "glucose", "analyze_personal_diet_sensitivity", "Personal Glycemic Diet Sensitivity",
        "Personalized 'Eat For Your Body' meal response rankings and glycemic sensitivity.",
        tier="core",
    ),
    AnalysisSpec(
        "glucose", "analyze_pixel_hr_vs_glucose", "Pixel Watch HR vs. CGM Glucose Correlation",
        "Cross-correlation and lag structure between high-resolution Pixel HR and CGM.",
        tier="core",
    ),
    AnalysisSpec(
        "glucose", "train_latest_glucose_models", "Retrain Latest Glucose Models",
        "Full retrain of non-invasive glucose ensemble on latest Stelo + 2s HR + nutrition data.",
        tier="extended",
    ),
    AnalysisSpec(
        "glucose", "explain_single_day_glucose", "Single-Day Out-of-Fold Glucose Deep-Dive",
        "Hour-by-hour out-of-fold SHAP explanation of predicted vs. actual CGM.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "glucose", "plot_daily_pixel_vs_glucose", "Daily Pixel Watch vs. Stelo CGM LOOCV",
        "Leave-one-day-out Pixel Watch glucose prediction vs. actual Stelo CGM.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "glucose", "plot_pixel_hourly_good_vs_bad", "Hourly Pixel Glucose: Best vs. Hardest Days",
        "Hour-by-hour error diagnostics comparing best and hardest prediction days.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "glucose", "analyze_lunch_response", "Postprandial Lunch CGM Response Snapshot",
        "5-minute Stelo CGM response curve following a logged lunch.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "glucose", "predict_today_glucose", "Hourly Glucose Forecast Snapshot (Dec 13)",
        "Out-of-sample hourly glucose forecast using wearable and meal context.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "glucose", "predict_tomorrow_glucose", "Next-Day Hourly Glucose Forecast Snapshot",
        "Full-day forward glucose breakdown forecast.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "glucose", "compare_today_pred_vs_stelo", "Forecast vs. Actual Stelo CGM Evaluation",
        "Evaluates predicted hourly glucose trajectory against observed Stelo CGM.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "glucose", "run_calibrated_today_glucose", "Calibrated Glucose Forecast Snapshot",
        "Bias-calibrated hourly glucose prediction comparison.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "glucose", "plot_today_2s_hr_actual_vs_pred", "2s HR Non-Invasive Evaluation (Dec 14)",
        "5-minute and hourly evaluation of 2-second HR glucose model.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "glucose", "plot_dec15_actual_vs_pred", "Zero-Leakage Actual vs. Predicted (Dec 15)",
        "Zero-leakage forward evaluation on Dec 15 Stelo readings.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "glucose", "run_learning_curve_dec16", "CGM Model Learning Curve (Dec 13-16)",
        "Tracks prediction error reduction as paired 5-minute training points grow.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "glucose", "predict_dec19_full_day", "Full-Day Glucose Estimation (Dec 19)",
        "All-meal + 2s Pixel HR + daily baseline full-day glycemic reconstruction.",
        tier="snapshot",
    ),
    # --- Physiology & Nutrition ---
    AnalysisSpec(
        "physiology", "run_nutrition_5way", "5-Way Nutrition Analytics Suite",
        "Macros, meal timing (after-8pm penalty), micronutrients, clusters, and recovery links.",
        tier="core",
    ),
    AnalysisSpec(
        "physiology", "run_pixel_2s_6models", "Pixel Watch 2-Second HR 6-Model Suite",
        "Six high-frequency signal & ML models on 458k+ 2-second Pixel Watch HR samples.",
        tier="core",
    ),
    AnalysisSpec(
        "physiology", "analyze_post_run_hrr", "Post-Run Heart Rate Recovery (HRR)",
        "Computes 1-min and 2-min post-run HR recovery kinetics from 2-second Pixel HR.",
        tier="extended",
    ),
    AnalysisSpec(
        "physiology", "analyze_hr_today", "High-Res HR Deep-Dive Snapshot (Dec 7)",
        "Intraday heart-rate dynamics and stress profile from Google Health API.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "physiology", "analyze_hr_dec9", "High-Res HR Deep-Dive Snapshot (Dec 9)",
        "Intraday heart-rate zones and circadian dynamics snapshot.",
        tier="snapshot",
    ),
    AnalysisSpec(
        "physiology", "run_optimal_meal_playbook", "Personal Optimal Meal Playbook & Recommender",
        "Ranks real Macroscope meals by low glycemic spike, high protein/fiber, and low next-day sodium/RHR penalty.",
        tier="core",
    ),
    AnalysisSpec(
        "physiology", "run_race_time_predictor", "Running Race-Time & Aerobic Threshold Predictor",
        "Models pace-vs-HR efficiency across 2,700+ Garmin runs and projects 5K/10K/Half/Marathon times.",
        tier="core",
    ),
    AnalysisSpec(
        "physiology", "run_sensor_calibration_audit", "3-Wearable Sensor Calibration & Agreement Audit",
        "Bland-Altman bias, correlation, and calibration across WHOOP, Garmin, and Pixel Watch (RHR, HRV, VO2 Max).",
        tier="core",
    ),
    AnalysisSpec(
        "physiology", "run_workout_timing_optimizer", "Circadian Workout Timing & Running Performance Optimizer",
        "Analyzes running pace/efficiency and controlled overnight recovery/RHR/HRV/sleep across local workout start times.",
        tier="core",
    ),
    AnalysisSpec(
        "physiology", "run_body_composition_performance", "Body Composition vs. Running Performance & VO2 Max",
        "11-year weight (2015–2026) and 7-year body fat % analysis vs. VO2 Max, running pace, power (W/kg), EF, and HRV sweet spots.",
        tier="core",
    ),
    AnalysisSpec(
        "physiology", "run_training_zone_distribution", "HR & Power Training Zone Distribution (80/20 Audit)",
        "Analyzes Garmin HR zones 1–5 (1,037 runs) and Power zones (561 runs), annual polarization, VO2 Max gain, and recovery cost per zone.",
        tier="core",
    ),
    AnalysisSpec(
        "physiology", "run_treadmill_hills_biomechanics", "Outdoor vs. Treadmill & Hill/Elevation Biomechanics",
        "Compares 800 outdoor vs. 244 treadmill runs across cadence, GCT, stride, vertical osc, power, EF & recovery, plus hill elevation cost.",
        tier="core",
    ),
    AnalysisSpec(
        "physiology", "run_overnight_spo2_biometrics", "Overnight SpO2, Respiratory Rate & Skin-Temp Stability",
        "High-res overnight Pixel SpO2 stability (25,915 readings) paired with 1,527 WHOOP nights of SpO2, breathing rate, and skin temp drivers.",
        tier="core",
    ),
    # --- Predictive ML, RL, DL, Graph & Frontier DS ---
    AnalysisSpec(
        "modeling", "run_illness_early_warning", "48-Hour Illness & Overtraining Early-Warning Detector",
        "Backtests multi-biomarker pre-illness detection against WHOOP Journal sick episodes and scores live 90d risk.",
        tier="core",
    ),
    AnalysisSpec(
        "modeling", "run_seasonality_and_slump_fingerprint", "8-Year Seasonality, Heat Penalty & Slump Fingerprint",
        "Monthly biological rhythms (Jan–Dec), summer heat penalty vs. fall peak, year-over-year evolution, and 14-day slump lead-in/comeback curves.",
        tier="core",
    ),
    AnalysisSpec(
        "modeling", "train_shap_models", "6 XGBoost Predictive Models + SHAP",
        "Trains 6 time-series-split XGBoost models (Recovery, HRV, RHR, VO2, Sleep, Strain) with SHAP.",
        tier="core",
    ),
    AnalysisSpec(
        "modeling", "run_classic_stats_ml_and_rag", "Classic Stats, ML, Outlier & Semantic RAG",
        "MixedLM, LassoCV, ElasticNetCV, LightGBM, permutation tests, IsoForest/LOF, and TF-IDF+LSA RAG.",
        tier="core",
    ),
    AnalysisSpec(
        "modeling", "run_classic_9_ds_cs_suite", "9-Algorithm Classic DS, CS & Signal Suite",
        "FFT spectral analysis, Kalman filter, changepoint detection, PCA/SVD, and graph algorithms.",
        tier="core",
    ),
    AnalysisSpec(
        "modeling", "run_ml_suite", "Offline RL (FQI), Diet NLP & Banister Fitness-Fatigue",
        "Fitted Q-Iteration, TF-IDF+NMF meal topics, Banister impulse-response, and anomaly detection.",
        tier="core",
    ),
    AnalysisSpec(
        "modeling", "run_abm_simulation", "90-Day Digital-Twin Agent-Based Simulation",
        "Simulates 200 digital-twin agents across 4 habit strategies calibrated to health.db.",
        tier="core",
    ),
    AnalysisSpec(
        "modeling", "run_final_models", "Gaussian Process, 4-State HMM & Symbolic/PINN",
        "GP regression for Weight & VO2 Max, Gaussian HMM latent health states, and physics-informed models.",
        tier="core", required_packages=("hmmlearn",),
    ),
    AnalysisSpec(
        "modeling", "run_graph_suite", "Dynamic Health Graphs, Graphical Lasso & Node2Vec",
        "Era correlation networks, Graphical Lasso MST, Node2Vec embeddings, and Meal Graph Transformer.",
        tier="extended", required_packages=("torch",),
    ),
    AnalysisSpec(
        "modeling", "run_rl_suite", "5 Offline Reinforcement Learning Algorithms",
        "CQL, Constrained Safe RL (CMDP), 7-Day Model-Based MPC, Thompson Sampling, and Bandit policy.",
        tier="extended", required_packages=("torch",),
    ),
    AnalysisSpec(
        "modeling", "run_rnn_suite", "RNN, GRU, Delta-LSTM & LSTM Autoencoder",
        "Sequence forecasting on stationary 14d deltas and 7d anomaly autoencoding.",
        tier="extended", required_packages=("torch",),
    ),
    AnalysisSpec(
        "modeling", "run_9_models", "6 Advanced ML/AI Models + 3 GNNs",
        "End-to-end benchmark of deep tabular and Graph Neural Network architectures.",
        tier="extended", required_packages=("torch",),
    ),
    AnalysisSpec(
        "modeling", "run_remaining_5", "VAR+IRF, 1D-CNN/TCN, 2D VAE, DTW & Quantile XGB",
        "Vector autoregression, temporal CNNs, variational autoencoders, DTW clustering, and quantiles.",
        tier="extended", required_packages=("torch",),
    ),
    AnalysisSpec(
        "modeling", "run_genai_5", "5 Generative AI & GAN-Family Health Models",
        "WGAN-GP, Conditional Diffusion, Tabular VAE, Counterfactual Generator, and Synthetic Twin.",
        tier="extended", required_packages=("torch",), timeout_sec=360,
    ),
    AnalysisSpec(
        "modeling", "run_deep_analytics_4", "4 Deep Analytics Suites",
        "Cross-wearable deep physiological analytics across health.db and Google Health streams.",
        tier="extended", required_packages=("torch",),
    ),
    AnalysisSpec(
        "modeling", "run_5_extra_analytics", "5 Extra Multi-Modal Analytics",
        "Extended cross-domain glycemic, recovery, and training load analytics.",
        tier="extended", required_packages=("torch",),
    ),
    AnalysisSpec(
        "modeling", "run_7_frontier_ds", "7 Frontier Data Science Techniques",
        "Conformal prediction, optimal transport, topological/spectral, and causal discovery.",
        tier="extended", required_packages=("torch",),
    ),
    AnalysisSpec(
        "modeling", "run_sota_suite", "SOTA Foundation Models (TabPFN, Chronos, EconML)",
        "Zero-shot forecasting and foundation tabular models (requires optional [frontier] extra).",
        tier="optional_dep", required_packages=("tabpfn", "chronos", "econml", "sentence_transformers"),
    ),
]


def _missing_packages(pkgs: tuple[str, ...]) -> list[str]:
    return [p for p in pkgs if importlib.util.find_spec(p) is None]


def run_single_analysis(spec: AnalysisSpec, settings: Settings | None = None) -> RunRecord:
    """Execute one analysis module in an isolated subprocess and persist outputs to OutputStore."""
    settings = settings or get_settings()
    store = OutputStore(settings)
    run_dir = settings.run_dir(spec.domain, spec.name)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ran_at = datetime.now(timezone.utc).isoformat()
    missing = _missing_packages(spec.required_packages)
    if missing:
        rec = RunRecord(
            analysis_id=spec.analysis_id,
            domain=spec.domain,
            name=spec.name,
            module=spec.module,
            title=spec.title,
            description=spec.description,
            tier=spec.tier,
            status="skipped",
            ran_at=ran_at,
            duration_sec=0.0,
            exit_code=0,
            stderr_tail=f"Missing optional packages: {', '.join(missing)}",
        )
        return store.save_run(rec, stdout="", stderr=rec.stderr_tail)

    env = os.environ.copy()
    env["HEALTH_DB_PATH"] = str(settings.db_path)
    env["HEALTH_ARTIFACT_DIR"] = str(fig_dir)
    env["HEALTH_OUTPUT_DIR"] = str(settings.output_dir)
    env["HEALTH_REPORTS_DIR"] = str(settings.reports_dir)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("NUMEXPR_NUM_THREADS", "2")

    cmd = [sys.executable, "-m", spec.module, *spec.extra_args]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(settings.repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=spec.timeout_sec,
        )
        duration = round(time.monotonic() - t0, 2)
        status = "success" if proc.returncode == 0 else "failed"
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        exit_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        duration = round(time.monotonic() - t0, 2)
        status = "timeout"
        stdout = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        stderr = f"Timed out after {spec.timeout_sec}s"
        exit_code = -1

    # Discover generated figures and extra artifacts
    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(settings.repo_root.resolve()))
        except ValueError:
            return str(p)

    figures = sorted(_rel(p) for p in fig_dir.glob("*.png"))
    if spec.name == "daily_brief":
        brief_figs = settings.reports_dir / "figures" / "daily_brief"
        if brief_figs.exists():
            figures = sorted(set(figures + [_rel(p) for p in brief_figs.glob("*.png")]))

    extras = sorted(
        _rel(p)
        for p in fig_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".json", ".csv", ".md", ".html"}
    )

    rec = RunRecord(
        analysis_id=spec.analysis_id,
        domain=spec.domain,
        name=spec.name,
        module=spec.module,
        title=spec.title,
        description=spec.description,
        tier=spec.tier,
        status=status,
        ran_at=ran_at,
        duration_sec=duration,
        exit_code=exit_code,
        figures=figures,
        highlights=extract_highlights(stdout),
        stderr_tail=stderr.strip()[-600:] if status != "success" else "",
        extra_artifacts=extras,
    )
    return store.save_run(rec, stdout=stdout, stderr=stderr)


def select_specs(
    domains: list[str] | None = None,
    modules: list[str] | None = None,
    tiers: list[str] | None = None,
) -> list[AnalysisSpec]:
    specs = ANALYSIS_REGISTRY
    if domains:
        dset = set(domains)
        specs = [s for s in specs if s.domain in dset]
    if modules:
        mset = set(modules)
        specs = [s for s in specs if s.name in mset or s.analysis_id in mset]
    if tiers:
        tset = set(tiers)
        specs = [s for s in specs if s.tier in tset]
    return specs


def run_analyses(
    domains: list[str] | None = None,
    modules: list[str] | None = None,
    tiers: list[str] | None = None,
    workers: int = 4,
    resume: bool = False,
    settings: Settings | None = None,
) -> list[RunRecord]:
    """Run selected analyses concurrently and persist all results into OutputStore."""
    settings = settings or get_settings()
    specs = select_specs(domains=domains, modules=modules, tiers=tiers)
    if resume:
        done = {r.analysis_id for r in OutputStore(settings).list_runs() if r.status == "success"}
        specs = [s for s in specs if s.analysis_id not in done]
    results: list[RunRecord] = []

    print(f"Running {len(specs)} analysis module(s) with {workers} worker(s)...", flush=True)
    if workers <= 1 or len(specs) <= 1:
        for sp in specs:
            rec = run_single_analysis(sp, settings=settings)
            print(f"  [{rec.status.upper():7s}] {rec.analysis_id:45s} ({rec.duration_sec:5.1f}s, {len(rec.figures)} figs)", flush=True)
            results.append(rec)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(run_single_analysis, sp, settings): sp for sp in specs}
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                print(f"  [{rec.status.upper():7s}] {rec.analysis_id:45s} ({rec.duration_sec:5.1f}s, {len(rec.figures)} figs)", flush=True)
                results.append(rec)

    results.sort(key=lambda r: (r.domain, r.name))
    ok = sum(1 for r in results if r.status == "success")
    sk = sum(1 for r in results if r.status == "skipped")
    fl = len(results) - ok - sk
    print(f"\nCompleted: {ok} succeeded, {sk} skipped, {fl} failed.", flush=True)
    return results
