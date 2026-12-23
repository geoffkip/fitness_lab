# Personal Fitness & Health Analytics

A production-structured, multi-wearable personal health analytics platform uniting **WHOOP**, **Garmin**, **Google Health / Pixel Watch (2-second HR)**, **Dexcom Stelo CGM**, and **Macroscope Nutrition** into a local SQLite warehouse (`health.db`) with modular causal inference, Marketing Mix Modeling (MMM), glycemic AI, high-resolution physiology, predictive ML/SHAP, reinforcement learning, automated HTML/Markdown reporting, and executed Jupyter notebooks.

> **Privacy & Security:** Personal databases (`health.db`), OAuth tokens (`.health_tokens/`), raw CSV exports (`*.csv`), and credential configs (`email_config.json`, `.env`) are strictly excluded via [`.gitignore`](.gitignore) and never tracked in version control.

---

## Executive Reports & Executed Notebooks

All **61 registered analysis modules** (across 6 domains, **100% passing**, generating **99 visual charts**) have been executed and compiled into browsable HTML & Markdown reports and reproducible notebooks:

| Resource | Format | Description |
| :--- | :---: | :--- |
| [**Executive Dashboard**](reports/index.html) | HTML | Unified KPI overview, Executive Findings & Actionable Protocol, domain navigation, run registry, and inline charts |
| [**Plain-English Data & Methods Guide**](reports/GUIDE.md) · ([HTML](reports/guide.html)) | MD / HTML | Jargon-free guide to every wearable data source and all 19 statistical, causal, MMM, CGM, and AI methods/metrics |
| [**Master Findings Summary**](reports/SUMMARY.md) | Markdown | GitHub-native synthesis of actionable takeaways, live KPIs, domain tables, and plain-English findings for all 61 modules |
| [**Latest Daily Health Brief**](reports/daily_brief.md) · ([HTML](reports/daily_brief.html)) | MD / HTML | Chart-backed readiness, recovery, sleep, and training-load brief |

### Domain Reports & Companion Notebooks

| Domain | HTML Report | Markdown Report | Executed Jupyter Notebook | Passed | Charts |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Causal Inference & Counterfactuals** | [`causal_inference.html`](reports/causal_inference.html) | [`causal_inference.md`](reports/causal_inference.md) | [`02_causal_inference_and_recovery.ipynb`](notebooks/02_causal_inference_and_recovery.ipynb) | 12 / 12 | 16 |
| **Health Marketing Mix Modeling (MMM)** | [`health_mmm.html`](reports/health_mmm.html) | [`health_mmm.md`](reports/health_mmm.md) | [`04_health_mmm_and_habit_optimization.ipynb`](notebooks/04_health_mmm_and_habit_optimization.ipynb) | 3 / 3 | 3 |
| **Dexcom Stelo CGM & Glycemic AI** | [`glucose_cgm.html`](reports/glucose_cgm.html) | [`glucose_cgm.md`](reports/glucose_cgm.md) | [`03_glucose_cgm_and_glycemic_ai.ipynb`](notebooks/03_glucose_cgm_and_glycemic_ai.ipynb) | 24 / 24 | 27 |
| **Physiology, High-Res HR & Nutrition** | [`physiology_nutrition.html`](reports/physiology_nutrition.html) | [`physiology_nutrition.md`](reports/physiology_nutrition.md) | [`01_data_overview_and_physiology.ipynb`](notebooks/01_data_overview_and_physiology.ipynb) | 5 / 5 | 7 |
| **Predictive ML, SHAP, RL, DL & Graph AI** | [`ml_modeling.html`](reports/ml_modeling.html) | [`ml_modeling.md`](reports/ml_modeling.md) | [`05_ml_shap_and_predictive_modeling.ipynb`](notebooks/05_ml_shap_and_predictive_modeling.ipynb) | 16 / 16 | 43 |
| **Daily Readiness Brief** | [`daily_brief_report.html`](reports/daily_brief_report.html) | [`daily_brief_report.md`](reports/daily_brief_report.md) | [`01_data_overview_and_physiology.ipynb`](notebooks/01_data_overview_and_physiology.ipynb) | 1 / 1 | 3 |

---

## Multi-Wearable Data & Key Verified Findings

### Warehouse Snapshot (`653,848` total records, 2015–2026)

| Metric | Value | Scope & Context |
| :--- | :---: | :--- |
| **WHOOP Recovery** | **71.3%** | 30-day avg: 69.6% · Green recovery days: 61.7% (`1,527` days) |
| **WHOOP HRV / RHR** | **140.8 ms / 40.1 bpm** | 30-day HRV: 134.9 ms · Mean sleep duration: `7.05 h` |
| **Garmin VO2 Max** | **48.2** | Peak: `53.0` · `6,295` activities (`2,714` runs, `320` rides, `930` strength) |
| **Dexcom Stelo CGM** | **109.8 mg/dL** | TIR (70–140 mg/dL): **91.4%** · GMI: **5.94%** (`37,444` readings / 53 days) |
| **Macroscope Nutrition** | **2,373 kcal/day** | Avg `105.1g` protein, `247.2g` carbs, `26.8g` fiber (`4,547` total logged meals) |
| **Pixel Watch 2s HR** | **463,294 samples** | 2-second autonomic heart-rate stream for HRR kinetics & non-invasive CGM AI |
| **WHOOP Journal** | **95,263 entries** | `1,123` days across `196` tracked lifestyle & recovery behaviors |

### Headline Analytical Takeaways
- **Causal Recovery Drivers:** Double Machine Learning (XGBoost DML) and Bayesian causal posteriors estimate a next-morning recovery impact of **−4.1% pts** and **+1.45 bpm RHR** following high-load running days, while cross-fitted AIPW across 95k WHOOP journal rows identifies multi-day lagged ("hangover") recovery effects alongside strong protective sleep/hydration behaviors.
- **Cycling Cross-Training Counterfactuals:** Progressive fixed-effects OLS (`n=732` runs) finds cycling volume is associated with **+1.69 spm** running cadence (`p < 0.0001`), and Synthetic Control / CausalImpact analyses show aerobic efficiency preservation during reduced-running blocks.
- **Health Marketing Mix Modeling (MMM):** Weekly VO2 Max MMM (`n=266` weeks, `R²=0.368`, `MAE=1.79 pts`) combines geometric adstock carryover and Hill diminishing-returns curves, compared head-to-head against Bayesian non-negative HalfNormal MAP priors with SLSQP budget optimization.
- **Non-Invasive Glycemic AI:** Daily Pixel Watch Resting HR strongly tracks 24h mean glucose (`r=+0.886`, `p=2.85e-17`) and overnight fasting glucose (`r=+0.838`). Leave-one-day-out Pixel Watch models reach **`R²=+0.873`, `MAE=4.21 mg/dL`** at the daily level, and 2-second HR + nutrition models reach **`MAE=12.3–12.6 mg/dL`** at 5-minute resolution.
- **Latent Physiological States & Graphs:** PCA captures **63.4%** of physiological variance in 3 components (led by Recovery `+0.55`, HRV `+0.52`, RHR `−0.46`); dynamic correlation networks confirm tight coupling across `Rec↔HRV (+0.84)`, `Strain↔Steps (+0.67)`, and `RHR↔HRV (−0.65)`.

---

## Architecture & Repository Layout

```text
fitness_health/
├── pyproject.toml                   # PEP 621 package metadata, optional extras, CLI entrypoint, ruff & pytest config
├── Makefile                         # Repeatable targets: install, sync, run-core, run-all, report, notebooks, test, lint
├── README.md                        # Project documentation (this file)
├── src/
│   └── fitness_health/
│       ├── config.py                # Centralized Settings & env-overridable path resolution (zero hardcoded paths)
│       ├── db.py                    # Shared SQLite context manager & schema/date-span metadata inspector
│       ├── output_store.py          # Thread-safe OutputStore managing outputs/manifest.json, JSON-aware highlights & logs
│       ├── cli.py                   # Unified `fitness-health` CLI (info, list, sync, run, report, notebooks, brief)
│       ├── ingestion/               # DB init, WHOOP/Garmin/Google Health API sync, daemon, backfill & CSV importers (8 modules)
│       ├── causal/                  # RDD, DiD, Synthetic Control, CausalImpact, DML/AIPW, Uplift, Cox survival (12 modules)
│       ├── mmm/                     # Ridge + Hill MMM, Bayesian HalfNormal MAP MMM, PyMC-Marketing MCMC (3 modules)
│       ├── glucose/                 # Dexcom Stelo CGM, diet sensitivity, SHAP, GlucoFM & 2s HR glucose AI (24 modules)
│       ├── physiology/              # 2-second Pixel HR models, post-run HRR kinetics, 5-way nutrition analytics (5 modules)
│       ├── modeling/                # XGBoost/SHAP, Offline RL, RNN/LSTM, GNN/Graphs, ABM, HMM/GP, GenAI, Frontier DS (16 modules)
│       └── reporting/               # Daily brief, parallel runner, HTML/Markdown report generator, Jupyter notebook builder
├── outputs/
│   ├── manifest.json                # Master machine-readable registry of every analysis run (status, runtime, highlights, figures)
│   ├── summary/kpis_and_findings.json
│   └── runs/<domain>/<module>/      # Structured metadata.json & stdout.txt per executed module
├── reports/
│   ├── index.html                   # Interactive Executive Health Analytics Dashboard
│   ├── SUMMARY.md                   # Master Markdown findings summary
│   ├── <domain>.html & <domain>.md  # Per-domain HTML & Markdown reports
│   └── figures/<domain>/*.png       # Canonical generated visual charts referenced by HTML & Markdown reports
├── notebooks/                       # 5 executed Jupyter notebooks with inline tables & embedded matplotlib charts
└── tests/                           # Pytest suite verifying config, DB access, OutputStore, reporting, syntax & CLI registry
```

---

## Quickstart

### 1. Install (Recommended via `uv`)

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[deep,notebooks,dev]"
```

Optional extras:
- `.[deep]` — PyTorch + `hmmlearn` (for deep learning, GNN, RNN, GenAI, HMM suites)
- `.[bayesian]` — `pymc-marketing` + `arviz` (for full NUTS MCMC MMM)
- `.[frontier]` — `econml`, `tabpfn`, `chronos-forecasting`, `sentence-transformers`
- `.[notebooks]` — Jupyter, `nbformat`, `nbconvert`, `ipykernel`
- `.[dev]` — `pytest`, `ruff`

### 2. Inspect Environment & Database

```bash
.venv/bin/fitness-health info
.venv/bin/fitness-health list
```

### 3. Sync Latest Wearable Data

```bash
# Sync past 7 days across WHOOP, Garmin, and Google Health
.venv/bin/fitness-health sync --days 7

# First-time OAuth setup helpers (if needed)
.venv/bin/python -m fitness_health.ingestion.sync_health --whoop-auth-url
.venv/bin/python -m fitness_health.ingestion.sync_health --google-auth-url
```

### 4. Run Analyses & Regenerate Reports / Notebooks

```bash
# Run core suites concurrently (idempotent --resume skips already-succeeded runs)
.venv/bin/fitness-health run --core --workers 2

# Run a specific domain or single module
.venv/bin/fitness-health run --domain causal --workers 2
.venv/bin/fitness-health run --module run_health_mmm

# Run all tiers (core + extended + snapshots)
make run-all

# Regenerate all HTML & Markdown reports and execute all 5 Jupyter notebooks
.venv/bin/fitness-health report
.venv/bin/fitness-health notebooks

# Generate latest Daily Health Brief (Markdown & HTML)
.venv/bin/fitness-health brief --no-email
```

---

## Configuration & Environment Variables

All paths and credentials are resolved centrally in [`src/fitness_health/config.py`](src/fitness_health/config.py):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `HEALTH_DB_PATH` | `<repo>/health.db` | Path to SQLite multi-wearable warehouse |
| `HEALTH_TOKEN_DIR` | `~/.health_tokens` | Local OAuth token & email config directory (gitignored) |
| `HEALTH_OUTPUT_DIR` | `<repo>/outputs` | Structured `manifest.json` and per-run metadata/logs |
| `HEALTH_REPORTS_DIR` | `<repo>/reports` | Generated HTML & Markdown reports and canonical figures |
| `HEALTH_NOTEBOOKS_DIR` | `<repo>/notebooks` | Generated & executed Jupyter notebooks |
| `HEALTH_SYNC_TZ` | `America/New_York` | Local timezone for daily rollups and briefs |
| `WHOOP_CLIENT_ID`, `WHOOP_CLIENT_SECRET_RAW` | — | WHOOP OAuth2 credentials (`http://localhost:3000/callback`) |
| `GARMIN_PERSONAL_API_KEY_RAW` | — | Garmin Official Personal API key |
| `GOOGLE_HEALTH_CLIENT_ID`, `GOOGLE_HEALTH_CLIENT_SECRET` | — | Google Health v4 OAuth2 PKCE credentials |

---

## Testing & Code Quality

```bash
make test   # Runs pytest across config, DB, OutputStore, reporting, CLI & syntax integrity
make lint   # Runs ruff check on src/ and tests/
```

Every analysis module runs in an isolated subprocess with bounded OpenMP/BLAS thread pools (`OMP_NUM_THREADS=2`, `n_jobs=2`) and thread-safe manifest writes so concurrent execution never suffers CPU oversubscription or race conditions.
