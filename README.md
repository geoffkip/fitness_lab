# Personal Health Analytics

Code-only repository of sync, data-engineering, causal inference, machine learning, reinforcement learning, graph analytics, signal processing, and Bayesian MMM scripts built for multi-wearable personal health data (WHOOP, Garmin, Pixel Watch / Google Health, Stelo CGM, and Macroscope nutrition logs).

> **Privacy Note:** No personal health databases (`health.db`), OAuth tokens (`.health_tokens/`), raw exports (`*.csv`), or config files (`email_config.json`) are tracked in this repository.

## Key Modules
- **Sync & Ingestion:** `init_db.py`, `sync_health.py`, `auto_sync.py`, `backfill_all.py`, `ingest_whoop_exports.py`, `ingest_and_analyze_journal.py`, `sync_google_nutrition.py`, `daily_brief.py`
- **Causal Inference & Counterfactuals:** `run_rdd_analysis.py`, `run_cycling_cadence_causal.py`, `run_cycling_synthetic_control.py`, `run_causal_impact_cycling.py`, `run_advanced_causal.py`, `run_bayesian_causal.py`, `run_journal_causal_suite5.py`
- **Marketing Mix Modeling (MMM):** `run_health_mmm.py` (Ridge + Hill saturation), `run_bayesian_mmm_comparison.py` (HalfNormal non-negative MAP + bootstrap CIs), `run_pymc_marketing_mmm.py` (PyMC-Marketing v1.6.1 NUTS MCMC)
- **Classic Stats, ML, Graphs & RAG:** `run_classic_stats_ml_and_rag.py` (MixedLM, LassoCV, ElasticNetCV, LightGBM, permutation/power tests, IsoForest/LOF, TF-IDF+LSA RAG), `run_graph_suite.py` (Dynamic era graphs, Graphical Lasso MST, Node2Vec, PyTorch Meal Graph Transformer), `run_classic_9_ds_cs_suite.py`
- **Deep Learning, RL, Frontier DS & CGM/2s HR:** `run_9_models.py`, `run_rl_suite.py`, `run_7_frontier_ds.py`, `run_pixel_2s_6models.py`, `run_2s_hr_glucose_model.py`, `train_latest_glucose_models.py`, `predict_dec19_full_day.py`
