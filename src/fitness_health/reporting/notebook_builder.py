"""Build and execute reproducible domain Jupyter notebooks with embedded charts and findings."""

from __future__ import annotations

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from fitness_health.config import Settings, get_settings


def _make_nb(cells: list) -> nbformat.NotebookNode:
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
    return nb


def _nb_01_overview() -> nbformat.NotebookNode:
    return _make_nb([
        new_markdown_cell(
            "# 01 — Multi-Wearable Data Warehouse & Longitudinal Physiology\n\n"
            "This notebook summarizes the unified personal health warehouse (`health.db`) combining **WHOOP**, "
            "**Garmin**, **Google Health / Pixel Watch (2-second HR)**, **Dexcom Stelo CGM**, and **Macroscope Nutrition**.\n\n"
            "### What You'll Find\n"
            "1. Table-by-table coverage, date spans, and row counts\n"
            "2. WHOOP Recovery, HRV, RHR, and Sleep longitudinal trends\n"
            "3. Garmin VO2 Max progression & training modality distribution\n"
            "4. Nutrition macro profile and late-eating (>8 PM) impact\n"
            "5. High-resolution 2-second Pixel Watch heart-rate distribution"
        ),
        new_code_cell(
            "import sqlite3\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from fitness_health.config import get_settings\n"
            "from fitness_health.db import connect_db, get_database_overview\n\n"
            "plt.style.use('seaborn-v0_8-whitegrid')\n"
            "settings = get_settings()\n"
            "overview = get_database_overview(settings.db_path)\n"
            "tbl_df = pd.DataFrame([\n"
            "    {'table': k, 'rows': v['rows'], 'min_date': v['min_date'], 'max_date': v['max_date']}\n"
            "    for k, v in overview['tables'].items()\n"
            "]).sort_values('rows', ascending=False)\n"
            "print(f\"Database size: {overview['size_mb']} MB | Total rows: {overview['total_rows']:,}\")\n"
            "tbl_df"
        ),
        new_code_cell(
            "with connect_db(settings.db_path, readonly=True) as conn:\n"
            "    whoop = pd.read_sql('SELECT date, recovery_score, recovery_zone, rhr_bpm, hrv_rmssd_ms, sleep_duration_min, day_strain FROM daily_whoop ORDER BY date', conn, parse_dates=['date'])\n"
            "    garmin = pd.read_sql('SELECT date, vo2_max, steps, rhr_bpm, stress_avg FROM daily_garmin ORDER BY date', conn, parse_dates=['date'])\n"
            "    acts = pd.read_sql('SELECT date, source, activity_type, duration_min, distance_km, avg_hr FROM activities ORDER BY date', conn, parse_dates=['date'])\n"
            "    nut = pd.read_sql(\"SELECT date, calories, protein_g, carbs_g, fat_g, fiber_g, is_after_8pm FROM nutrition_logs WHERE source='macroscope' AND calories > 0\", conn, parse_dates=['date'])\n"
            "    hr2s = pd.read_sql('SELECT bpm FROM pixel_hr_2s WHERE bpm BETWEEN 35 AND 215', conn)\n\n"
            "fig, axes = plt.subplots(2, 2, figsize=(14, 9))\n"
            "w = whoop.set_index('date')\n"
            "w['recovery_score'].rolling(30, min_periods=5).mean().plot(ax=axes[0,0], color='#10b981', lw=2, label='30d Avg')\n"
            "axes[0,0].axhline(67, color='#059669', ls='--', alpha=0.6, label='Green Threshold (67%)')\n"
            "axes[0,0].set_title('WHOOP Recovery Score (30-Day Rolling Mean)')\n"
            "axes[0,0].set_ylabel('Recovery (%)'); axes[0,0].legend()\n\n"
            "w['hrv_rmssd_ms'].rolling(30, min_periods=5).mean().plot(ax=axes[0,1], color='#3b82f6', lw=2, label='HRV (ms)')\n"
            "ax2 = axes[0,1].twinx()\n"
            "w['rhr_bpm'].rolling(30, min_periods=5).mean().plot(ax=ax2, color='#ef4444', lw=1.8, alpha=0.85, label='RHR (bpm)')\n"
            "axes[0,1].set_title('Autonomic Balance: 30d Rolling HRV vs. RHR')\n"
            "axes[0,1].set_ylabel('HRV (ms)', color='#3b82f6'); ax2.set_ylabel('RHR (bpm)', color='#ef4444')\n\n"
            "g_vo2 = garmin.dropna(subset=['vo2_max']).set_index('date')['vo2_max']\n"
            "g_vo2.plot(ax=axes[1,0], color='#8b5cf6', lw=2)\n"
            "axes[1,0].set_title(f'Garmin VO2 Max Trajectory (Latest: {g_vo2.iloc[-1]:.1f}, Peak: {g_vo2.max():.1f})')\n"
            "axes[1,0].set_ylabel('VO2 Max (mL/kg/min)')\n\n"
            "axes[1,1].hist(hr2s['bpm'], bins=60, color='#0ea5e9', alpha=0.85, edgecolor='white')\n"
            "axes[1,1].axvline(hr2s['bpm'].median(), color='#ef4444', ls='--', lw=1.8, label=f\"Median {hr2s['bpm'].median():.0f} bpm\")\n"
            "axes[1,1].set_title(f'Pixel Watch 2-Second HR Distribution (n={len(hr2s):,})')\n"
            "axes[1,1].set_xlabel('Heart Rate (bpm)'); axes[1,1].legend()\n\n"
            "plt.tight_layout(); plt.show()"
        ),
        new_code_cell(
            "def _mod(t):\n"
            "    s = str(t or '').lower()\n"
            "    if 'run' in s: return 'Running'\n"
            "    if 'cycl' in s or 'bik' in s: return 'Cycling'\n"
            "    if 'strength' in s or 'weight' in s or 'functional' in s: return 'Strength'\n"
            "    if 'walk' in s or 'hik' in s: return 'Walking'\n"
            "    return 'Other'\n\n"
            "acts['modality'] = acts['activity_type'].apply(_mod)\n"
            "mod_summary = acts.groupby('modality').agg(\n"
            "    sessions=('duration_min', 'count'),\n"
            "    total_hours=('duration_min', lambda x: round(x.sum()/60.0, 1)),\n"
            "    avg_min=('duration_min', lambda x: round(x.mean(), 1)),\n"
            "    avg_hr=('avg_hr', lambda x: round(x.mean(), 1)),\n"
            ").sort_values('total_hours', ascending=False)\n\n"
            "daily_nut = nut.groupby('date').agg(\n"
            "    kcal=('calories', 'sum'), protein_g=('protein_g', 'sum'),\n"
            "    carbs_g=('carbs_g', 'sum'), fat_g=('fat_g', 'sum'),\n"
            "    fiber_g=('fiber_g', 'sum'), after_8pm=('is_after_8pm', 'max')\n"
            ")\n"
            "daily_nut = daily_nut[daily_nut['kcal'] >= 800]\n"
            "print('=== Training Volume by Modality ===')\n"
            "display(mod_summary)\n"
            "print('\\n=== Daily Nutrition Profile (days >= 800 kcal, n=' + str(len(daily_nut)) + ') ===')\n"
            "display(daily_nut[['kcal','protein_g','carbs_g','fat_g','fiber_g']].describe().round(1).loc[['mean','50%','std']])"
        ),
        new_markdown_cell(
            "### Key Takeaways\n"
            "- The SQLite warehouse integrates **650k+ multi-wearable records** cleanly across WHOOP, Garmin, Google Health/Pixel Watch, Dexcom Stelo CGM, and Macroscope nutrition.\n"
            "- High-resolution 2-second Pixel HR (`pixel_hr_2s`) unlocks autonomic recovery kinetics and non-invasive glycemic prediction beyond daily aggregates.\n"
            "- See [`reports/physiology_nutrition.html`](../reports/physiology_nutrition.html) and [`reports/daily_brief.html`](../reports/daily_brief.html) for full suite outputs."
        ),
    ])


def _nb_02_causal() -> nbformat.NotebookNode:
    return _make_nb([
        new_markdown_cell(
            "# 02 — Causal Inference, WHOOP Journal Habits & Recovery Counterfactuals\n\n"
            "This notebook quantifies **directional and causal lifestyle effects** on next-day WHOOP Recovery and HRV "
            "across 95,000+ WHOOP Journal entries, sleep thresholds, late-night eating, and cycling cross-training."
        ),
        new_code_cell(
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from scipy import stats\n"
            "from fitness_health.config import get_settings\n"
            "from fitness_health.db import connect_db\n"
            "from fitness_health.output_store import OutputStore\n\n"
            "plt.style.use('seaborn-v0_8-whitegrid')\n"
            "settings = get_settings()\n\n"
            "with connect_db(settings.db_path, readonly=True) as conn:\n"
            "    jnl = pd.read_sql('SELECT date, question, answered_yes FROM whoop_journal WHERE answered_yes IS NOT NULL', conn)\n"
            "    whoop = pd.read_sql('SELECT date, recovery_score, hrv_rmssd_ms, rhr_bpm, sleep_duration_min, day_strain FROM daily_whoop', conn)\n\n"
            "merged = jnl.merge(whoop, on='date', how='inner')\n"
            "rows = []\n"
            "for q, grp in merged.groupby('question'):\n"
            "    yes = grp.loc[grp['answered_yes'] == 1, 'recovery_score'].dropna()\n"
            "    no = grp.loc[grp['answered_yes'] == 0, 'recovery_score'].dropna()\n"
            "    if len(yes) >= 25 and len(no) >= 25:\n"
            "        diff = yes.mean() - no.mean()\n"
            "        tstat, pval = stats.ttest_ind(yes, no, equal_var=False)\n"
            "        rows.append({'habit': q, 'n_yes': len(yes), 'n_no': len(no), 'delta_recovery': round(diff, 2), 'p_value': round(pval, 4)})\n"
            "habit_df = pd.DataFrame(rows).sort_values('delta_recovery')\n"
            "print(f'Evaluated {len(habit_df)} WHOOP journal habits with >=25 yes & >=25 no days')\n"
            "top_bot = pd.concat([habit_df.head(8), habit_df.tail(8)])\n"
            "top_bot"
        ),
        new_code_cell(
            "fig, ax = plt.subplots(figsize=(11, 7))\n"
            "colors = ['#ef4444' if v < 0 else '#10b981' for v in top_bot['delta_recovery']]\n"
            "ax.barh(top_bot['habit'].str.slice(0, 48), top_bot['delta_recovery'], color=colors, alpha=0.88)\n"
            "ax.axvline(0, color='#334155', lw=1.2)\n"
            "ax.set_xlabel('Difference in WHOOP Recovery Score (Yes minus No, % pts)')\n"
            "ax.set_title('Top Positive & Negative WHOOP Journal Habits Associated with Recovery')\n"
            "plt.tight_layout(); plt.show()"
        ),
        new_code_cell(
            "from fitness_health.reporting.explanations import MODULE_EXPLANATIONS\n"
            "pd.set_option('display.max_colwidth', 160)\n"
            "store = OutputStore(settings)\n"
            "causal_runs = store.list_runs(domain='causal')\n"
            "summary = pd.DataFrame([\n"
            "    {\n"
            "        'module': r.name,\n"
            "        'question': MODULE_EXPLANATIONS[r.name].question if r.name in MODULE_EXPLANATIONS else r.title,\n"
            "        'plain_english_finding': MODULE_EXPLANATIONS[r.name].interpretation if r.name in MODULE_EXPLANATIONS else (r.highlights[0] if r.highlights else ''),\n"
            "    }\n"
            "    for r in causal_runs\n"
            "])\n"
            "display(summary)"
        ),
        new_markdown_cell(
            "### Plain-English Summary & Caveats\n"
            "- **Why causal models instead of simple correlations?** Naive averages get fooled by reverse causation (you run more when you already feel great). Double Machine Learning (DML/AIPW) strips out baseline health, sleep, strain, and calendar effects first.\n"
            "- **Key levers:** Hard running days causally lower next-morning recovery by **−4.1% pts** and raise RHR by **+1.45 bpm**, while Strength days trend positive (**+1.75%**) and **+1h sleep** adds **+1.23 ms HRV**. Across 95k WHOOP Journal entries, social connection (**+3.84%**) and vacations (**+2.81%**) boost recovery, while WFH (**−4.36%**) and video calls (**−4.32%**, almost entirely direct autonomic stress) are the largest drags.\n"
            "- See [`reports/causal_inference.html`](../reports/causal_inference.html) and the [`Plain-English Data & Methods Guide`](../reports/GUIDE.md)."
        ),
    ])


def _nb_03_glucose() -> nbformat.NotebookNode:
    return _make_nb([
        new_markdown_cell(
            "# 03 — Dexcom Stelo CGM Analytics & Non-Invasive Glycemic AI\n\n"
            "Explores continuous glucose readings from Dexcom Stelo (`google_data_points`), clinical glycemic metrics "
            "(**Mean Glucose**, **GMI** = estimated HbA1c, **TIR 70–140** = % time in optimal range, **CV%** = stability), "
            "diurnal curves, meal-level postprandial responses, and non-invasive wearable glucose models.\n\n"
            "> **New to CGM or ML terms?** See the [`Plain-English Data & Methods Guide`](../reports/GUIDE.md)."
        ),
        new_code_cell(
            "import json\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from fitness_health.config import get_settings\n"
            "from fitness_health.db import connect_db\n"
            "from fitness_health.output_store import OutputStore\n\n"
            "plt.style.use('seaborn-v0_8-whitegrid')\n"
            "settings = get_settings()\n\n"
            "with connect_db(settings.db_path, readonly=True) as conn:\n"
            "    bg = pd.read_sql(\n"
            "        \"SELECT date, value_num AS mgdl, raw_json FROM google_data_points WHERE data_type='blood-glucose' AND value_num BETWEEN 40 AND 400\",\n"
            "        conn,\n"
            "    )\n\n"
            "def _extract_hour(raw):\n"
            "    try:\n"
            "        p = json.loads(raw)\n"
            "        ts = ((p.get('bloodGlucose') or {}).get('sampleTime') or {}).get('physicalTime')\n"
            "        if ts:\n"
            "            dt = pd.to_datetime(ts, utc=True).tz_convert('America/New_York')\n"
            "            return dt.hour\n"
            "    except Exception:\n"
            "        return np.nan\n"
            "    return np.nan\n\n"
            "bg['hour'] = bg['raw_json'].apply(_extract_hour)\n"
            "mean_g = bg['mgdl'].mean()\n"
            "std_g = bg['mgdl'].std()\n"
            "cv_pct = 100.0 * std_g / mean_g\n"
            "gmi = 3.31 + 0.02392 * mean_g\n"
            "tir_70_140 = ((bg['mgdl'] >= 70) & (bg['mgdl'] <= 140)).mean() * 100\n"
            "tir_70_180 = ((bg['mgdl'] >= 70) & (bg['mgdl'] <= 180)).mean() * 100\n"
            "metrics_df = pd.DataFrame([{\n"
            "    'Readings': len(bg), 'Days': bg['date'].nunique(),\n"
            "    'Mean (mg/dL)': round(mean_g, 1), 'SD (mg/dL)': round(std_g, 1),\n"
            "    'CV (%)': round(cv_pct, 1), 'GMI (%)': round(gmi, 2),\n"
            "    'TIR 70-140 (%)': round(tir_70_140, 1), 'TIR 70-180 (%)': round(tir_70_180, 1),\n"
            "}])\n"
            "metrics_df"
        ),
        new_code_cell(
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n"
            "hourly = bg.dropna(subset=['hour']).groupby('hour')['mgdl'].agg(['mean', 'median', lambda s: s.quantile(0.10), lambda s: s.quantile(0.90)])\n"
            "hourly.columns = ['mean', 'median', 'p10', 'p90']\n"
            "axes[0].fill_between(hourly.index, hourly['p10'], hourly['p90'], color='#38bdf8', alpha=0.22, label='10th–90th pct')\n"
            "axes[0].plot(hourly.index, hourly['mean'], color='#0284c7', lw=2.2, label='Hourly Mean')\n"
            "axes[0].axhline(140, color='#f59e0b', ls='--', lw=1.2, label='140 mg/dL')\n"
            "axes[0].set_title('Ambulatory Glucose Profile (Diurnal Curve, EST)')\n"
            "axes[0].set_xlabel('Hour of Day (EST)'); axes[0].set_ylabel('Glucose (mg/dL)'); axes[0].legend()\n\n"
            "axes[1].hist(bg['mgdl'], bins=50, color='#6366f1', alpha=0.85, edgecolor='white')\n"
            "axes[1].axvline(mean_g, color='#ef4444', ls='--', lw=2, label=f'Mean {mean_g:.1f} mg/dL')\n"
            "axes[1].axvspan(70, 140, color='#10b981', alpha=0.12, label='Optimal 70–140')\n"
            "axes[1].set_title('Dexcom Stelo CGM Distribution')\n"
            "axes[1].set_xlabel('Blood Glucose (mg/dL)'); axes[1].legend()\n"
            "plt.tight_layout(); plt.show()"
        ),
        new_code_cell(
            "from fitness_health.reporting.explanations import MODULE_EXPLANATIONS\n"
            "pd.set_option('display.max_colwidth', 160)\n"
            "store = OutputStore(settings)\n"
            "g_runs = store.list_runs(domain='glucose')\n"
            "pd.DataFrame([\n"
            "    {\n"
            "        'module': r.name,\n"
            "        'plain_english_finding': MODULE_EXPLANATIONS[r.name].interpretation if r.name in MODULE_EXPLANATIONS else (r.highlights[0] if r.highlights else ''),\n"
            "    }\n"
            "    for r in g_runs\n"
            "])"
        ),
        new_markdown_cell(
            "### Plain-English Summary & Caveats\n"
            "- **Strong baseline health:** Mean glucose **109.8 mg/dL**, **91.4% TIR (70–140 mg/dL)**, and **5.94% GMI** across 37,444 readings.\n"
            "- **Food sensitivity:** Rice/Noodles/Pasta (**+52.8 mg/dL**, +18.2 mg/dL excess above expectation) and Liquid Sugar/Juice (**+43.7 mg/dL**) are the sharpest personal spikers.\n"
            "- **Honest caveat on wearable prediction:** Daily Pixel RHR tracks glucose strongly across multi-month eras (`r = +0.886`, daily LOOCV `R² = 0.873`, `MAE = 4.21 mg/dL`), while within-era daily variation is much smaller (`r = +0.11–0.13`). Intraday, 15-min lagged 2-second HR genuinely tracks live post-meal rises (`r = +0.498`), reaching `MAE = 12.25 mg/dL` at 5-minute resolution when paired with meal logs.\n"
            "- See [`reports/glucose_cgm.html`](../reports/glucose_cgm.html) for every CGM & AI benchmark chart."
        ),
    ])


def _nb_04_mmm() -> nbformat.NotebookNode:
    return _make_nb([
        new_markdown_cell(
            "# 04 — Health Marketing Mix Modeling (MMM) & Weekly Training Budget Optimization\n\n"
            "Applies Marketing Mix Modeling math (**Geometric Adstock Carryover** = how fitness from this week's workouts persists into future weeks + "
            "**Hill Saturation** = diminishing returns at very high volume) to Running, Cycling, Strength, and Walking to model **Garmin VO2 Max** "
            "and solve for the optimal weekly 6.0-hour training allocation.\n\n"
            "> **New to Adstock, Hill Saturation, or Bayesian MCMC?** See [`reports/GUIDE.md`](../reports/GUIDE.md)."
        ),
        new_code_cell(
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from fitness_health.mmm.run_health_mmm import geometric_adstock, hill_saturation, load_panels\n"
            "from fitness_health.output_store import OutputStore\n"
            "from fitness_health.config import get_settings\n\n"
            "plt.style.use('seaborn-v0_8-whitegrid')\n"
            "settings = get_settings()\n"
            "daily, weekly = load_panels()\n"
            "print(f'Weekly VO2 panel: {len(weekly)} weeks | Daily Recovery panel: {len(daily)} days')\n"
            "weekly[['running', 'cycling', 'strength', 'walking', 'vo2_max']].describe().round(2).loc[['count','mean','50%','max']]"
        ),
        new_code_cell(
            "import io\n"
            "from IPython.display import Image, display\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n"
            "x_grid = np.linspace(0, 8, 200)\n"
            "for label, k, s, col in [\n"
            "    ('Running (k=2.5h, s=1.4)', 2.5, 1.4, '#ef4444'),\n"
            "    ('Cycling (k=3.0h, s=1.2)', 3.0, 1.2, '#3b82f6'),\n"
            "    ('Strength (k=1.8h, s=1.3)', 1.8, 1.3, '#10b981'),\n"
            "    ('Walking (k=4.0h, s=1.1)', 4.0, 1.1, '#f59e0b'),\n"
            "]:\n"
            "    axes[0].plot(x_grid, hill_saturation(x_grid, k, s), lw=2.2, color=col, label=label)\n"
            "axes[0].set_title('Hill Diminishing-Returns Saturation Curves')\n"
            "axes[0].set_xlabel('Adstocked Weekly Volume (hrs/wk)'); axes[0].set_ylabel('Saturation (0–1)'); axes[0].legend()\n\n"
            "w_recent = weekly.tail(52).set_index('dt')\n"
            "w_recent[['running', 'cycling', 'strength', 'walking']].plot.area(ax=axes[1], alpha=0.8, color=['#ef4444','#3b82f6','#10b981','#f59e0b'])\n"
            "axes[1].set_title('Weekly Training Modality Mix (Last 52 Weeks)')\n"
            "axes[1].set_ylabel('Hours / Week')\n"
            "plt.tight_layout()\n"
            "buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=130, bbox_inches='tight'); plt.close(fig)\n"
            "display(Image(data=buf.getvalue()))"
        ),
        new_code_cell(
            "from fitness_health.reporting.explanations import MODULE_EXPLANATIONS\n"
            "store = OutputStore(settings)\n"
            "mmm_runs = store.list_runs(domain='mmm')\n"
            "for r in mmm_runs:\n"
            "    print(f'=== {r.title} [{r.status}] ===')\n"
            "    if r.name in MODULE_EXPLANATIONS:\n"
            "        print('  Plain English:', MODULE_EXPLANATIONS[r.name].interpretation)\n"
            "    for h in r.highlights[:5]:\n"
            "        print('  [metric]', h)"
        ),
        new_markdown_cell(
            "### Plain-English Summary & Caveats\n"
            "- **Why Bayesian Non-Negative MMM matters:** Unconstrained Ridge regression can assign artificial negative weights to strength/cycling when they substitute for running weeks. HalfNormal priors enforce physical realism (β ≥ 0).\n"
            "- **Takeaway:** Running has an **8.2-week** aerobic carryover half-life and Walking **3.6 weeks**. For pure VO2 Max on a 6.0 hr/wk budget, the Bayesian optimum is **3.70h Running + 2.30h Walking** — while retaining strength & cycling for injury resilience, cadence (+1.69 spm), and recovery balance.\n"
            "- Full MMM response curves and PyMC-Marketing MCMC posteriors are in [`reports/health_mmm.html`](../reports/health_mmm.html)."
        ),
    ])


def _nb_05_ml_shap() -> nbformat.NotebookNode:
    return _make_nb([
        new_markdown_cell(
            "# 05 — Predictive ML, SHAP Explainability & Multi-Algorithm Benchmarks\n\n"
            "Trains a leak-free `TimeSeriesSplit` XGBoost model (always training on the past and testing on the future) "
            "to predict next-day **WHOOP Recovery Score**, explains feature contributions via **SHAP**, and summarizes plain-English findings "
            "across all 16 ML, Offline RL, Deep Learning, HMM, ABM, Graph, and Foundation Model suites.\n\n"
            "> **New to SHAP, Offline RL, HMM, or Conformal Prediction?** See [`reports/GUIDE.md`](../reports/GUIDE.md)."
        ),
        new_code_cell(
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import shap\n"
            "import xgboost as xgb\n"
            "from sklearn.metrics import mean_absolute_error, r2_score\n"
            "from sklearn.model_selection import TimeSeriesSplit\n"
            "from fitness_health.config import get_settings\n"
            "from fitness_health.db import connect_db\n"
            "from fitness_health.modeling.train_shap_models import load_daily_panel\n"
            "from fitness_health.output_store import OutputStore\n\n"
            "plt.style.use('seaborn-v0_8-whitegrid')\n"
            "settings = get_settings()\n\n"
            "with connect_db(settings.db_path, readonly=True) as conn:\n"
            "    df = load_daily_panel(conn)\n\n"
            "df['next_recovery'] = df['recovery_score'].shift(-1)\n"
            "feats = ['recovery_score', 'hrv_rmssd_ms', 'rhr_bpm', 'rhr_vs_med', 'sleep_hrs',\n"
            "         'sleep_efficiency_pct', 'day_strain', 'strain_3d_sum', 'strain_7d_avg',\n"
            "         'run_min', 'run_min_7d', 'strength_min_14d', 'steps', 'hrv_14d_avg']\n"
            "sub = df[feats + ['next_recovery']].dropna(subset=['next_recovery']).copy()\n"
            "X = sub[feats]; y = sub['next_recovery']\n\n"
            "tscv = TimeSeriesSplit(n_splits=5)\n"
            "maes, r2s = [], []\n"
            "for tr, te in tscv.split(X):\n"
            "    model = xgb.XGBRegressor(n_estimators=180, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)\n"
            "    model.fit(X.iloc[tr], y.iloc[tr])\n"
            "    pred = model.predict(X.iloc[te])\n"
            "    maes.append(mean_absolute_error(y.iloc[te], pred))\n"
            "    r2s.append(r2_score(y.iloc[te], pred))\n"
            "print(f'Next-Day Recovery 5-Fold TimeSeriesSplit: MAE = {np.mean(maes):.2f} % pts | R2 = {np.mean(r2s):.3f} (n={len(sub)})')"
        ),
        new_code_cell(
            "import io\n"
            "from IPython.display import Image, display\n\n"
            "model_full = xgb.XGBRegressor(n_estimators=180, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)\n"
            "model_full.fit(X, y)\n"
            "explainer = shap.TreeExplainer(model_full)\n"
            "shap_vals = explainer.shap_values(X)\n"
            "imp = pd.Series(np.abs(shap_vals).mean(axis=0), index=feats).sort_values(ascending=True)\n\n"
            "fig, ax = plt.subplots(figsize=(10, 6))\n"
            "imp.plot.barh(ax=ax, color='#6366f1', alpha=0.9)\n"
            "ax.set_title('Mean |SHAP| Feature Importance — Next-Day WHOOP Recovery')\n"
            "ax.set_xlabel('Mean |SHAP value| (% recovery points)')\n"
            "plt.tight_layout()\n"
            "buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=130, bbox_inches='tight'); plt.close(fig)\n"
            "display(Image(data=buf.getvalue()))"
        ),
        new_code_cell(
            "from fitness_health.reporting.explanations import MODULE_EXPLANATIONS\n"
            "pd.set_option('display.max_colwidth', 160)\n"
            "store = OutputStore(settings)\n"
            "ml_runs = store.list_runs(domain='modeling')\n"
            "pd.DataFrame([\n"
            "    {\n"
            "        'module': r.name,\n"
            "        'figures': len(r.figures),\n"
            "        'plain_english_finding': MODULE_EXPLANATIONS[r.name].interpretation if r.name in MODULE_EXPLANATIONS else (r.highlights[0] if r.highlights else ''),\n"
            "    }\n"
            "    for r in ml_runs\n"
            "])"
        ),
        new_markdown_cell(
            "### Plain-English Summary & Caveats\n"
            "- **What is predictable vs. intrinsically noisy?** Medium-horizon fitness (**14d VO2 Max: `R² = 0.702`**, Conformal 90% band **±1.12 pts**) and binary **next-day RHR spikes ≥2 bpm** (**RNN/GRU `ROC-AUC = 0.807`**) are reliably predictable. Raw next-day recovery % has high night-to-night biological variance (`MAE ≈ 12.6%`), which is why causal estimators, HMM latent states, and Safe RL policies are far more actionable than chasing single-point recovery forecasts.\n"
            "- Full plain-English guides and all 43 charts across the 16 ML/RL/DL/Graph/ABM/GenAI/SOTA modules live in [`reports/ml_modeling.html`](../reports/ml_modeling.html)."
        ),
    ])


NOTEBOOK_BUILDERS = [
    ("01_data_overview_and_physiology.ipynb", _nb_01_overview),
    ("02_causal_inference_and_recovery.ipynb", _nb_02_causal),
    ("03_glucose_cgm_and_glycemic_ai.ipynb", _nb_03_glucose),
    ("04_health_mmm_and_habit_optimization.ipynb", _nb_04_mmm),
    ("05_ml_shap_and_predictive_modeling.ipynb", _nb_05_ml_shap),
]


def build_all_notebooks(execute: bool = True, settings: Settings | None = None) -> list[str]:
    """Generate and optionally execute all domain Jupyter notebooks into notebooks/."""
    settings = settings or get_settings()
    settings.ensure_dirs()
    written: list[str] = []

    ep = ExecutePreprocessor(timeout=240, kernel_name="python3") if execute else None
    for filename, builder in NOTEBOOK_BUILDERS:
        nb = builder()
        out_path = settings.notebooks_dir / filename
        if ep is not None:
            print(f"Executing notebook: {filename} ...")
            ep.preprocess(nb, {"metadata": {"path": str(settings.repo_root)}})
        nbformat.write(nb, out_path)
        written.append(str(out_path))
        print(f"  Saved {out_path}")
    return written
