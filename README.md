<div align="center">

# 🧬 Personal Fitness & Health Analytics

**A production multi-wearable intelligence platform turning 653,848 longitudinal health records into causal insights, optimal training budgets, non-invasive glycemic AI, and plain-English executive reports.**

[![Analyses Passing](https://img.shields.io/badge/Analyses-61%2F61%20Passing-10b981?style=for-the-badge&logo=checkmarx&logoColor=white)](reports/index.html)
[![Visual Charts](https://img.shields.io/badge/Charts-99%20Generated-38bdf8?style=for-the-badge&logo=plotly&logoColor=white)](reports/SUMMARY.md)
[![Blended VO2 Max](https://img.shields.io/badge/VO2%20Max%20Blended-50.4%20%7C%20Peak%2053.0-8b5cf6?style=for-the-badge&logo=strava&logoColor=white)](#-vo2-max-spotlight-garmin--pixel-watch-blended)
[![Database Rows](https://img.shields.io/badge/Multi--Wearable%20DB-653%2C848%20Rows-f59e0b?style=for-the-badge&logo=sqlite&logoColor=white)](#-personal-bests--multi-wearable-snapshot)
[![Python 3.12](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-12%2F12%20Pytest-22c55e?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![Ruff](https://img.shields.io/badge/Code%20Style-Ruff%20Clean-d7ff64?style=for-the-badge&logo=ruff&logoColor=black)](pyproject.toml)

![WHOOP](https://img.shields.io/badge/WHOOP-1%2C527d%20%2B%2095k%20Journal-111827?style=flat-square)
![Garmin](https://img.shields.io/badge/Garmin-6%2C295%20Workouts%20%7C%205%2C133%20mi-007cc3?style=flat-square)
![Pixel Watch](https://img.shields.io/badge/Pixel%20Watch-463k%202s%20HR%20Samples-4285f4?style=flat-square)
![Dexcom Stelo](https://img.shields.io/badge/Dexcom%20Stelo-37%2C444%20CGM%20Readings-059669?style=flat-square)
![Macroscope](https://img.shields.io/badge/Macroscope-4%2C547%20Meal%20Logs-ea580c?style=flat-square)

**[📊 Executive Dashboard](reports/index.html)** · **[📖 Plain-English Guide](reports/GUIDE.md)** · **[📝 Master Summary](reports/SUMMARY.md)** · **[🏆 VO2 Max & Bests](#-vo2-max-spotlight-garmin--pixel-watch-blended)** · **[💡 Personal Insights](#-what-653848-records--61-models-revealed-about-me)** · **[🖼️ Visual Showcase](#-visual-showcase)** · **[⚡ Quickstart](#-quickstart)**

</div>

---

> **Privacy & Security Guarantee:** Personal SQLite databases (`health.db`), OAuth tokens (`.health_tokens/`), raw CSV exports (`*.csv`), and secrets (`.env`, `email_config.json`) are strictly excluded via [`.gitignore`](.gitignore) and never tracked in version control.

---

## 🏆 VO2 Max Spotlight (Garmin + Pixel Watch Blended)

Combining **Garmin Connect** (`716` readings, 2020–2026) and **Google Health / Pixel Watch** (`164` readings, 2018–2026) across **`863` combined days** provides a cross-device consensus view of aerobic fitness — placing both devices firmly in the **Superior** cardiovascular tier:

| Device / Metric | Latest | All-Time Avg | 🏆 Highest Peak | Peak Date & Span |
| :--- | :---: | :---: | :---: | :--- |
| **Garmin Connect** (`daily_garmin`) | `48.2` | `48.7` | **🏆 `53.0`** | **Apr 9, 2023** (`n = 716`, 2020–2026) |
| **Pixel Watch / Google Health** (`daily_google`) | **`52.6`** | `49.4` | **🏆 `52.6`** | **Oct 6, 2026** (`n = 164`, 2018–2026 · climbed 50.4 → 52.6 Aug–Oct 2026) |
| **✨ Blended Consensus (Garmin + Pixel Avg)** | **🔥 `50.4`** | **`49.0`** | **🏆 `53.0` (Overall)** / **`52.6` (2026 Peak)** | **`863` combined days** (`48.8` union daily mean · `48.2` on exact same-day overlaps) |

---

## 🏅 Personal Bests & Multi-Wearable Snapshot

| Domain | Headline Average / Current | 🏆 All-Time Personal Best / Peak | Scope & Volume (`653,848` Rows) |
| :--- | :---: | :---: | :--- |
| **VO2 Max (Blended)** | **`50.4`** latest · **`49.0`** avg | **🏆 `53.0`** Garmin / **`52.6`** Pixel | `863` combined VO2 days (2018–2026) |
| **WHOOP Recovery** | **`71.3%`** avg (`69.6%` 30d) | **🏆 `98%`** (Apr 27, 2025) · `61.7%` Green | `1,527` days (2022–2026) |
| **Autonomic HRV / RHR** | **`140.8 ms`** / **`40.1 bpm`** | **🏆 `175.2 ms` HRV** · **🏆 `32 bpm` RHR** (Sep 3, 2025) | Elite parasympathetic tone |
| **Endurance Volume** | `7.05 h` avg sleep · `2,714` runs | **🏆 `5,132.8` total run miles** · **🏆 `26.24 mi` Marathon** | `6,295` workouts (`320` rides, `930` strength) · Peak Strain **`20.1/21`** |
| **Dexcom Stelo CGM** | **`109.8 mg/dL`** · **`91.4%` TIR** | **🏆 `98.9%` TIR (70–140)** (Jun 2025 block) · GMI **`5.94%`** | `37,444` 5-min readings across `53` days |
| **Macroscope Nutrition** | **`2,373 kcal`** · `105g` P · `27g` Fiber | `133` clean Macroscope days · `4,547` total meal entries | Linked directly to CGM & overnight RHR |
| **2s Pixel HR & Journal** | `59.3 bpm` non-workout daytime HR | **`463,294`** 2-second HR samples · **`95,263`** journal logs | `196` tracked WHOOP habits across `1,123` days |

---

## 💡 What 653,848 Records & 61 Models Revealed About Me

Every single finding below was tested across multiple causal, Bayesian, ML, and deep-learning methods — including honest caveats where simple correlations were misleading:

### 1. 🧠 Nervous System, Recovery & Stress Levers
- **Work stress hurts recovery *directly* — not by stealing sleep:** Across `95,263` WHOOP Journal rows, causal mediation shows **work video calls (`−4.32%` total; `−4.68%` direct autonomic)** and **WFH (`−4.36%`, `z = −4.31`, `−3.16 ms` HRV)** drag recovery almost entirely through direct sympathetic nervous-system load rather than fewer sleep hours.
- **Strongest natural recovery boosters:** **Connecting with family & friends (`+3.84%` recovery, `z = 3.07`, `−0.59 bpm` RHR, `+2.41 ms` HRV)** and **vacation days (`+2.81%`)** beat almost every supplement or gadget tracked.
- **Running taxes tomorrow; Strength lifts tomorrow:** Double Machine Learning (`n = 1,509` days) proves running days causally lower next-morning recovery by **`−4.10%`** (`p < 0.0001`), drop HRV **`−1.77 ms`**, and raise RHR **`+1.45 bpm`** (`P>0 = 100%`). By contrast, **Strength days trend positive (`+1.75%` recovery, `P>0 = 94%`)** — making lifting ideal on Yellow mornings.
- **Sleep pays off most when you're loaded:** Adding **+1 hr sleep** causally boosts HRV by **`+1.23 ms`** (`p = 0.009`) and running efficiency by **`+0.039`** (`p = 0.0008`). Causal Uplift (`X-Learner Qini = 0.129`) shows hitting ≥7h sleep yields its biggest Green-recovery payoff right after elevated 3-day strain.
- **Zero "app-badge bias":** Regression Discontinuity around WHOOP's 67% Green cutoff shows no jump in same-day strain (`τ = −0.06, p = 0.947`) — you naturally regulate effort by feel rather than chasing app colors.
- **2-second HR pinpoints workday stress:** Masking workouts reveals distinct non-exercise sympathetic spikes (e.g., 12:41–12:55 & 15:08–15:22 at **`+27 bpm`** above sleep baseline) clustering into gradual arousal vs. sharp surges.

### 2. 🏃 Aerobic Fitness, Training Budget & Cross-Training
- **Long aerobic memory (`8.2`-week half-life):** Bayesian Non-Negative MMM (`n = 266` weeks) finds **Running** has an `8.2`-week carryover half-life (`α = 0.92`) and **Walking** a `3.6`-week half-life (`α = 0.82`).
- **Optimal 6.0 hr/wk VO2 Max budget:** Bayesian MMM allocates **`3.70h` Running + `2.30h` Walking** (`+0.60 VO2 pts` per `+0.5h` marginal ROI), vs. actual 2026 avg (`1.70h` Run + `1.35h` Walk + `1.62h` Strength + `0.41h` Cycling) — while retaining cycling & strength for durability and cadence.
- **Cycling is an effective cross-training multiplier:** Ramping cycling (4.9h → 16.2h) beat the CausalImpact no-cycling counterfactual by **`+3.4%` Running Efficiency** (`p = 0.038`), boosted running cadence by **`+1.69 spm`** (`p < 0.0001`, `n = 732` runs), and preserved return-to-run efficiency (**`+0.013`** vs. **`−0.019`** with zero cycling) across running breaks.

### 3. 🩸 Glycemic Control, Personal Food Sensitivity & Non-Invasive Glucose AI
- **Top personal glucose spikers (controlling for carbs, starting BG & time):** **Rice & Noodles / Pasta** (`+52.8 mg/dL` mean peak rise, **`+18.2 mg/dL` excess** above carb-matched expectation — e.g., Chicken Pancit Bihon `+80 mg/dL`, iAUC 5,293) and **Liquid Sugar / Juice** (`+43.7 mg/dL`, `+8.8` excess; Mandarin + OJ `+72.5 mg/dL`). Meanwhile, fat/protein-buffered snacks (nuts, trail mix, dark chocolate) stay completely flat (`−6 to −20 mg/dL`).
- **Aerobic runs rapidly clear glucose:** Runs pull Stelo CGM down **`−7 to −43 mg/dL`** intra-session, and healthy post-meal clearance hits **`1.60 mg/dL/min`**.
- **Dinner sodium & meal size matter more than the 8 PM clock:** High sodium (`>3g`) causally raises next-morning RHR by **`+0.63 bpm`** (`P>0 = 98.7%`). Across 136 Macroscope days, **dinner sodium (`+0.41 bpm` RHR, `−1.41 ms` HRV per SD)** and **total calories (`+0.46 bpm` RHR)** drive overnight autonomic load more than meal clock-time alone — while severe under-fueling slightly shortens sleep (`kcal r = +0.20, p = 0.0065`).
- **Non-invasive wearable glucose estimation (with honest nuance):** Daily Pixel RHR tracks 24h mean glucose at **`r = +0.886` (`p = 2.85e-17`)** across eras (daily LOOCV **`R² = 0.873, MAE = 4.21 mg/dL`**), while within-era daily variation is modest (`r = +0.11–0.13`). Intraday, **15-min lagged 2-second HR** tracks real-time 5-min rises (`r = +0.498, p = 2e-8`), reaching **`MAE = 12.25 mg/dL`** with meal logs and **`7.8 mg/dL`** after a 1-point calibration.

### 4. 🤖 Hidden Physiological Regimes, AI Coach & Digital Twin Simulations
- **4 Hidden Physiological States (Gaussian HMM):** Unsupervised modeling separates **Peak Fitness** (310d: RHR 38.5, HRV 148, Rec 82.5%), **Solid Base** (504d: RHR 38.9, HRV 147, Rec 81.7% even at 13.8 strain), and **High-Load / Yellow** (575d: RHR 41.1, HRV 135, Rec 61.5%).
- **Peak fitness = tighter biological coupling:** Just 3 PCA axes capture **63.4%** of all daily variance; during Peak Fitness (Aug–Sep 2026), `Recovery↔HRV` reaches **`+0.92`** and `Recovery↔RHR` **`−0.75`**. NOTEARS causal discovery independently rediscovers `HRV → Recovery (+0.692)` and `HRV → RHR (−0.466)` straight from raw time series.
- **AI Pacing Policy & 90-Day Digital Twin (200 Agents):**
  - **Offline RL (FQI)** lifts expected multi-day health value **+16%** (`1.96 → 2.27`), and **Safe CMDP** recommends **Rest (`<8`)** or **Moderate/Lift (`8–12`)** on Yellow/Red mornings while saving **Hard (`14.5+`)** for Green readiness.
  - **90-Day ABM Simulation:** *Bike + Strength* maximizes Green days (**`69.9%`** vs. `52.1%` baseline); *Alternating Pro* wins the overall composite (**`48.9` VO2, `170 lbs`, `59.7%` Green, `0` Red days**); *Back-to-Back + High Sodium* drops Green days to **`39.1%`**.
- **What is predictable vs. noisy:** **14-day VO2 Max (`R² = 0.702`, Conformal ±1.12 pts)** and **next-day RHR spikes ≥2 bpm (`RNN/GRU ROC-AUC = 0.807`)** are reliably predictable — whereas raw next-day recovery % is intrinsically noisy (`MAE ≈ 12.6%`), making RHR-spike alerts and causal levers far more actionable.

---

## 🖼️ Visual Showcase

<table>
  <tr>
    <td width="50%" align="center">
      <a href="reports/causal_inference.html#run_journal_causal"><img src="reports/figures/causal/run_journal_causal__whoop_journal_causal_ate.png" alt="WHOOP Journal Causal AIPW ATE"></a>
      <br><sub><b>Causal Inference:</b> Naive vs. AIPW Causal Habit Effects (95k Journal Rows)</sub>
    </td>
    <td width="50%" align="center">
      <a href="reports/health_mmm.html#run_bayesian_mmm_comparison"><img src="reports/figures/mmm/run_bayesian_mmm_comparison__bayesian_mmm_comparison.png" alt="Bayesian MMM vs Ridge MMM"></a>
      <br><sub><b>Health MMM:</b> Bayesian Non-Negative Saturation & 6 hr/wk Training Optimizer</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="reports/glucose_cgm.html#plot_daily_pixel_vs_glucose"><img src="reports/figures/glucose/plot_daily_pixel_vs_glucose__pixel_only_daily_glucose.png" alt="Pixel Watch vs Stelo CGM LOOCV"></a>
      <br><sub><b>Glycemic AI:</b> Non-Invasive Pixel Watch Daily Glucose LOOCV (R² = 0.873, MAE 4.21)</sub>
    </td>
    <td width="50%" align="center">
      <a href="reports/ml_modeling.html#run_final_models"><img src="reports/figures/modeling/run_final_models__final_hmm_transitions.png" alt="4-State Gaussian HMM Physiological Regimes"></a>
      <br><sub><b>Latent Regimes:</b> 4-State Gaussian HMM Discovering Peak, Base & Fatigued States</sub>
    </td>
  </tr>
</table>

---

## 📊 Executive Reports, Plain-English Guide & Executed Notebooks

All **61 registered analysis modules** (**100% passing**, **99 visual charts**) include structured 4-part plain-English guides (**Question · Data Used · How the Model Works · What the Results Mean**):

| Resource | Format | Description |
| :--- | :---: | :--- |
| [**📊 Executive Dashboard**](reports/index.html) | HTML | Unified KPI cards (incl. Blended VO2 Max), Executive Protocol, domain hub, and full 61-module registry |
| [**📖 Plain-English Data & Methods Guide**](reports/GUIDE.md) · ([HTML](reports/guide.html)) | MD / HTML | Jargon-free guide to every wearable source and all 19 causal, MMM, CGM, RL, and ML methods/metrics |
| [**📝 Master Findings Summary**](reports/SUMMARY.md) | Markdown | GitHub-native synthesis of actionable takeaways, live KPIs, and plain-English findings for all 61 modules |
| [**📋 Latest Daily Health Brief**](reports/daily_brief.md) · ([HTML](reports/daily_brief.html)) | MD / HTML | Chart-backed readiness, recovery, sleep, and training-load brief |

### Domain Reports & Executed Jupyter Notebooks

| Domain | HTML Report | Markdown Report | Executed Jupyter Notebook | Passed | Charts |
| :--- | :--- | :--- | :--- | :---: | :---: |
| ⚗️ **Causal Inference & Counterfactuals** | [`causal_inference.html`](reports/causal_inference.html) | [`causal_inference.md`](reports/causal_inference.md) | [`02_causal_inference_and_recovery.ipynb`](notebooks/02_causal_inference_and_recovery.ipynb) | 12 / 12 | 16 |
| 📈 **Health Marketing Mix Modeling (MMM)** | [`health_mmm.html`](reports/health_mmm.html) | [`health_mmm.md`](reports/health_mmm.md) | [`04_health_mmm_and_habit_optimization.ipynb`](notebooks/04_health_mmm_and_habit_optimization.ipynb) | 3 / 3 | 3 |
| 🩸 **Dexcom Stelo CGM & Glycemic AI** | [`glucose_cgm.html`](reports/glucose_cgm.html) | [`glucose_cgm.md`](reports/glucose_cgm.md) | [`03_glucose_cgm_and_glycemic_ai.ipynb`](notebooks/03_glucose_cgm_and_glycemic_ai.ipynb) | 24 / 24 | 27 |
| ❤️ **Physiology, High-Res HR & Nutrition** | [`physiology_nutrition.html`](reports/physiology_nutrition.html) | [`physiology_nutrition.md`](reports/physiology_nutrition.md) | [`01_data_overview_and_physiology.ipynb`](notebooks/01_data_overview_and_physiology.ipynb) | 5 / 5 | 7 |
| 🧠 **Predictive ML, SHAP, RL, DL & Graph AI** | [`ml_modeling.html`](reports/ml_modeling.html) | [`ml_modeling.md`](reports/ml_modeling.md) | [`05_ml_shap_and_predictive_modeling.ipynb`](notebooks/05_ml_shap_and_predictive_modeling.ipynb) | 16 / 16 | 43 |
| 📋 **Daily Readiness Brief** | [`daily_brief_report.html`](reports/daily_brief_report.html) | [`daily_brief_report.md`](reports/daily_brief_report.md) | [`01_data_overview_and_physiology.ipynb`](notebooks/01_data_overview_and_physiology.ipynb) | 1 / 1 | 3 |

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
        DB[("SQLite health.db\n653,848 rows · 10 tables")]
    end

    subgraph Core["src/fitness_health/ (61 Modules)"]
        C1["ingestion/ (8)"]
        C2["causal/ (12)"]
        C3["mmm/ (3)"]
        C4["glucose/ (24)"]
        C5["physiology/ (5)"]
        C6["modeling/ (16)"]
    end

    subgraph Outputs["Structured Outputs & Reports"]
        OS["outputs/manifest.json\nJSON-Aware Highlights & Logs"]
        REP["reports/*.html & *.md\n99 Charts + Plain-English Guide"]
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
fitness_health/
├── pyproject.toml                   # PEP 621 package metadata, optional extras, CLI entrypoint, ruff & pytest config
├── Makefile                         # Repeatable targets: install, sync, run-core, run-all, report, notebooks, test, lint
├── README.md                        # Project showcase & documentation (this file)
├── src/
│   └── fitness_health/
│       ├── config.py                # Centralized Settings & env-overridable path resolution (zero hardcoded paths)
│       ├── db.py                    # Shared SQLite context manager & schema/date-span metadata inspector
│       ├── output_store.py          # Thread-safe OutputStore managing outputs/manifest.json, JSON-aware highlights & logs
│       ├── cli.py                   # Unified `fitness-health` CLI (info, list, sync, run, report, notebooks, brief)
│       ├── ingestion/               # DB init, WHOOP/Garmin/Google Health API sync, daemon, backfill & CSV importers (8)
│       ├── causal/                  # RDD, DiD, Synthetic Control, CausalImpact, DML/AIPW, Uplift, Cox survival (12)
│       ├── mmm/                     # Ridge + Hill MMM, Bayesian HalfNormal MAP MMM, PyMC-Marketing MCMC (3)
│       ├── glucose/                 # Dexcom Stelo CGM, diet sensitivity, SHAP, GlucoFM & 2s HR glucose AI (24)
│       ├── physiology/              # 2-second Pixel HR models, post-run HRR kinetics, 5-way nutrition analytics (5)
│       ├── modeling/                # XGBoost/SHAP, Offline RL, RNN/LSTM, GNN/Graphs, ABM, HMM/GP, GenAI, Frontier DS (16)
│       └── reporting/               # explanations.py, daily_brief.py, runner.py, report_generator.py, notebook_builder.py
├── outputs/
│   ├── manifest.json                # Master machine-readable registry of every analysis run
│   ├── summary/kpis_and_findings.json
│   └── runs/<domain>/<module>/      # Structured metadata.json & stdout.txt per executed module
├── reports/
│   ├── index.html & SUMMARY.md      # Executive Dashboard & Master Markdown Summary
│   ├── guide.html & GUIDE.md        # Plain-English Data, Methods & Metrics Guide
│   ├── <domain>.html & <domain>.md  # Per-domain HTML & Markdown reports
│   └── figures/<domain>/*.png       # 99 canonical generated charts
├── notebooks/                       # 5 executed Jupyter notebooks with inline tables & embedded charts
└── tests/                           # 12 pytest tests (config, DB, OutputStore, 100% explanation coverage, syntax & CLI)
```

</details>

---

## ⚡ Quickstart

```bash
# 1. Install with uv (pick extras as needed: deep, bayesian, frontier, notebooks, dev)
uv venv .venv
uv pip install --python .venv/bin/python -e ".[deep,bayesian,frontier,notebooks,dev]"

# 2. Inspect warehouse stats & registered analyses
.venv/bin/fitness-health info
.venv/bin/fitness-health list

# 3. Sync latest data from WHOOP, Garmin, and Google Health
.venv/bin/fitness-health sync --days 7

# 4. Run analyses (bounded OpenMP/BLAS threads, idempotent --resume) & rebuild reports/notebooks
.venv/bin/fitness-health run --core --workers 2
.venv/bin/fitness-health report
.venv/bin/fitness-health notebooks
.venv/bin/fitness-health brief --no-email

# 5. Test & lint
make test   # pytest (12/12 passing)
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
| `HEALTH_REPORTS_DIR` | `<repo>/reports` | Generated HTML & Markdown reports and canonical figures |
| `HEALTH_NOTEBOOKS_DIR` | `<repo>/notebooks` | Generated & executed Jupyter notebooks |
| `HEALTH_SYNC_TZ` | `America/New_York` | Local timezone for daily rollups and briefs |
| `WHOOP_CLIENT_ID`, `WHOOP_CLIENT_SECRET_RAW` | — | WHOOP OAuth2 credentials (`http://localhost:3000/callback`) |
| `GARMIN_PERSONAL_API_KEY_RAW` | — | Garmin Official Personal API key |
| `GOOGLE_HEALTH_CLIENT_ID`, `GOOGLE_HEALTH_CLIENT_SECRET` | — | Google Health v4 OAuth2 PKCE credentials |

</details>
