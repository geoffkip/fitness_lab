"""Executive & per-domain HTML and Markdown report generator for fitness_health."""

from __future__ import annotations

import html
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fitness_health.config import Settings, get_settings
from fitness_health.db import connect_db, get_database_overview
from fitness_health.output_store import OutputStore, RunRecord
from fitness_health.reporting.cockpit_builder import build_cockpit_html
from fitness_health.reporting.explanations import (
    DATA_SOURCES_GUIDE,
    METHODS_GLOSSARY,
    MODULE_EXPLANATIONS,
)

DOMAIN_META: dict[str, dict[str, str]] = {
    "causal": {
        "slug": "causal_inference",
        "title": "Causal Inference & Counterfactuals",
        "icon": "⚗️",
        "notebook": "../notebooks/02_causal_inference_and_recovery.ipynb",
        "summary": (
            "Quasi-experimental and doubly-robust causal estimates across WHOOP recovery, "
            "journal behaviors (95k+ entries), cycling cross-training, and glycemic dynamics "
            "(RDD, DiD, Synthetic Control, CausalImpact, AIPW/DML, Uplift, Cox survival)."
        ),
    },
    "mmm": {
        "slug": "health_mmm",
        "title": "Health Marketing Mix Modeling (MMM)",
        "icon": "📈",
        "notebook": "../notebooks/04_health_mmm_and_habit_optimization.ipynb",
        "summary": (
            "Geometric adstock carryover, Hill diminishing-returns saturation curves, Ridge vs. "
            "Bayesian HalfNormal MAP comparison, and SLSQP optimal weekly training-budget allocation."
        ),
    },
    "glucose": {
        "slug": "glucose_cgm",
        "title": "Dexcom Stelo CGM & Glycemic AI",
        "icon": "🩸",
        "notebook": "../notebooks/03_glucose_cgm_and_glycemic_ai.ipynb",
        "summary": (
            "Continuous glucose monitoring analytics (TIR, GMI, postprandial spikes, meal glycemic "
            "sensitivity) and non-invasive blood glucose prediction from 2-second Pixel Watch HR & diet."
        ),
    },
    "physiology": {
        "slug": "physiology_nutrition",
        "title": "Physiology, High-Res HR & Nutrition",
        "icon": "❤️",
        "notebook": "../notebooks/01_data_overview_and_physiology.ipynb",
        "summary": (
            "463k+ 2-second Pixel Watch heart-rate analytics, post-run Heart Rate Recovery (HRR), "
            "and 5-way Macroscope & Google Health nutrition modeling."
        ),
    },
    "modeling": {
        "slug": "ml_modeling",
        "title": "Predictive ML, SHAP, RL, DL & Graph AI",
        "icon": "🧠",
        "notebook": "../notebooks/05_ml_shap_and_predictive_modeling.ipynb",
        "summary": (
            "XGBoost + SHAP explainability, classic stats & RAG, signal processing, Offline RL, "
            "HMM/Gaussian Processes, 90-day ABM digital twins, GNNs, RNN/LSTM, and Generative AI."
        ),
    },
    "reporting": {
        "slug": "daily_brief_report",
        "title": "Daily Readiness & Executive Brief",
        "icon": "📋",
        "notebook": "../notebooks/01_data_overview_and_physiology.ipynb",
        "summary": (
            "Automated daily readiness, training load, nutrition, and multi-wearable trend brief."
        ),
    },
}


def compute_live_kpis(settings: Settings) -> dict[str, Any]:
    """Query health.db for crisp top-level physiological & dataset KPIs."""
    overview = get_database_overview(settings.db_path)
    kpis: dict[str, Any] = {"overview": overview, "metrics": {}}
    if not overview.get("exists"):
        return kpis

    with connect_db(settings.db_path, readonly=True) as conn:
        cur = conn.cursor()

        def q1(sql: str) -> Any:
            try:
                return cur.execute(sql).fetchone()
            except sqlite3.Error:
                return None

        # WHOOP overall & 30d
        w_all = q1("""
            SELECT COUNT(*), AVG(recovery_score), AVG(hrv_rmssd_ms), AVG(rhr_bpm),
                   AVG(sleep_duration_min)/60.0, AVG(day_strain),
                   SUM(CASE WHEN recovery_zone='green' THEN 1 ELSE 0 END)*100.0/NULLIF(COUNT(recovery_score),0)
            FROM daily_whoop
        """)
        w_30 = q1("""
            SELECT AVG(recovery_score), AVG(hrv_rmssd_ms), AVG(rhr_bpm),
                   AVG(sleep_duration_min)/60.0, AVG(day_strain)
            FROM daily_whoop WHERE date >= (SELECT date(MAX(date), '-30 days') FROM daily_whoop)
        """)
        # Garmin & Pixel Watch VO2 max + activities
        vo2 = q1("""
            SELECT MAX(vo2_max), AVG(vo2_max),
                   (SELECT vo2_max FROM daily_garmin WHERE vo2_max IS NOT NULL ORDER BY date DESC LIMIT 1)
            FROM daily_garmin WHERE vo2_max IS NOT NULL
        """)
        p_vo2 = q1("""
            SELECT MAX(vo2_max), AVG(vo2_max),
                   (SELECT vo2_max FROM daily_google WHERE vo2_max IS NOT NULL ORDER BY date DESC LIMIT 1)
            FROM daily_google WHERE vo2_max IS NOT NULL
        """)
        acts = q1("""
            SELECT COUNT(*),
                   SUM(CASE WHEN LOWER(activity_type) LIKE '%run%' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN LOWER(activity_type) LIKE '%cycl%' OR LOWER(activity_type) LIKE '%bik%' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN LOWER(activity_type) LIKE '%strength%' OR LOWER(activity_type) LIKE '%weight%' THEN 1 ELSE 0 END)
            FROM activities
        """)
        # CGM glucose
        cgm = q1("""
            SELECT COUNT(*), COUNT(DISTINCT date), AVG(value_num),
                   SUM(CASE WHEN value_num BETWEEN 70 AND 140 THEN 1 ELSE 0 END)*100.0/NULLIF(COUNT(*),0),
                   MIN(value_num), MAX(value_num)
            FROM google_data_points WHERE data_type='blood-glucose' AND value_num BETWEEN 40 AND 400
        """)
        # Nutrition
        nut_cnt = q1("SELECT COUNT(*), COUNT(DISTINCT date) FROM nutrition_logs")
        nut_avg = q1("""
            SELECT AVG(k), AVG(p), AVG(c), AVG(f) FROM (
                SELECT date, SUM(calories) k, SUM(protein_g) p, SUM(carbs_g) c, SUM(fiber_g) f
                FROM nutrition_logs WHERE source='macroscope' AND calories > 0
                GROUP BY date HAVING SUM(calories) BETWEEN 800 AND 6000
            )
        """)
        # Journal
        jnl = q1("SELECT COUNT(*), COUNT(DISTINCT date), COUNT(DISTINCT question) FROM whoop_journal")

        def r1(v: Any, digits: int = 1) -> float | None:
            return round(float(v), digits) if v is not None else None

        mean_g = float(cgm[2]) if (cgm and cgm[2] is not None) else None
        gmi = round(3.31 + 0.02392 * mean_g, 2) if mean_g is not None else None

        g_peak = r1(vo2[0]) if vo2 else None
        g_avg = r1(vo2[1]) if vo2 else None
        g_lat = r1(vo2[2]) if vo2 else None
        p_peak = r1(p_vo2[0]) if p_vo2 else None
        p_avg = r1(p_vo2[1]) if p_vo2 else None
        p_lat = r1(p_vo2[2]) if p_vo2 else None
        lat_vals = [v for v in (g_lat, p_lat) if v is not None]
        avg_vals = [v for v in (g_avg, p_avg) if v is not None]
        peak_vals = [v for v in (g_peak, p_peak) if v is not None]

        kpis["metrics"] = {
            "whoop_days": int(w_all[0]) if w_all else 0,
            "whoop_avg_recovery": r1(w_all[1]) if w_all else None,
            "whoop_avg_hrv": r1(w_all[2]) if w_all else None,
            "whoop_avg_rhr": r1(w_all[3]) if w_all else None,
            "whoop_avg_sleep_hrs": r1(w_all[4], 2) if w_all else None,
            "whoop_avg_strain": r1(w_all[5]) if w_all else None,
            "whoop_green_pct": r1(w_all[6]) if w_all else None,
            "whoop_30d_recovery": r1(w_30[0]) if w_30 else None,
            "whoop_30d_hrv": r1(w_30[1]) if w_30 else None,
            "whoop_30d_rhr": r1(w_30[2]) if w_30 else None,
            "whoop_30d_sleep_hrs": r1(w_30[3], 2) if w_30 else None,
            "garmin_vo2_peak": g_peak,
            "garmin_vo2_avg": g_avg,
            "garmin_vo2_latest": g_lat,
            "pixel_vo2_peak": p_peak,
            "pixel_vo2_avg": p_avg,
            "pixel_vo2_latest": p_lat,
            "blended_vo2_latest": round(sum(lat_vals) / len(lat_vals), 1) if lat_vals else None,
            "blended_vo2_avg": round(sum(avg_vals) / len(avg_vals), 1) if avg_vals else None,
            "vo2_highest_peak": max(peak_vals) if peak_vals else None,
            "activities_total": int(acts[0]) if acts else 0,
            "activities_runs": int(acts[1] or 0) if acts else 0,
            "activities_rides": int(acts[2] or 0) if acts else 0,
            "activities_strength": int(acts[3] or 0) if acts else 0,
            "cgm_readings": int(cgm[0]) if cgm else 0,
            "cgm_days": int(cgm[1]) if cgm else 0,
            "cgm_mean_mgdl": r1(cgm[2]) if cgm else None,
            "cgm_tir_70_140_pct": r1(cgm[3]) if cgm else None,
            "cgm_gmi": gmi,
            "nutrition_entries": int(nut_cnt[0]) if nut_cnt else 0,
            "nutrition_days": int(nut_cnt[1]) if nut_cnt else 0,
            "nutrition_avg_kcal": r1(nut_avg[0], 0) if nut_avg else None,
            "nutrition_avg_protein_g": r1(nut_avg[1]) if nut_avg else None,
            "nutrition_avg_carbs_g": r1(nut_avg[2]) if nut_avg else None,
            "nutrition_avg_fiber_g": r1(nut_avg[3]) if nut_avg else None,
            "journal_rows": int(jnl[0]) if jnl else 0,
            "journal_days": int(jnl[1]) if jnl else 0,
            "journal_questions": int(jnl[2]) if jnl else 0,
        }
    return kpis


def _copy_figures_for_reports(runs: list[RunRecord], settings: Settings) -> dict[str, list[str]]:
    """Copy run figures into reports/figures/<domain>/ and return relative paths from reports/."""
    fig_map: dict[str, list[str]] = {}
    for run in runs:
        dest_dir = settings.reports_dir / "figures" / run.domain
        dest_dir.mkdir(parents=True, exist_ok=True)
        rels: list[str] = []
        for fig_rel in run.figures:
            src = settings.repo_root / fig_rel
            if not src.exists():
                continue
            dst_name = f"{run.name}__{src.name}"
            dst = dest_dir / dst_name
            if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
                shutil.copy2(src, dst)
            rels.append(f"figures/{run.domain}/{dst_name}")
        fig_map[run.analysis_id] = rels
    return fig_map


SHARED_CSS = """
:root {
  --bg: #0a0e18;
  --surface: #111827;
  --surface-2: #182235;
  --chart-bg: #0b1120;
  --border: #24324a;
  --text: #edf2fa;
  --muted: #94a3b8;
  --accent: #38bdf8;
  --accent-soft: rgba(56, 189, 248, 0.16);
  --accent-2: #818cf8;
  --green: #10b981;
  --amber: #f59e0b;
  --red: #ef4444;
  --ring-track: #1e293b;
  --topbar-bg: rgba(10, 14, 24, 0.88);
  --hero-bg: linear-gradient(135deg, #121c34 0%, #0f172a 58%, #1a1638 100%);
  --takeaway-bg: rgba(16, 185, 129, 0.10);
  --takeaway-border: rgba(16, 185, 129, 0.32);
  --takeaway-text: #d1fae5;
  --takeaway-strong: #6ee7b7;
  --shadow: 0 4px 20px rgba(0, 0, 0, 0.22);
  --radius: 13px;
}
:root[data-theme="light"] {
  --bg: #f4f7fb;
  --surface: #ffffff;
  --surface-2: #f1f5f9;
  --chart-bg: #f8fafc;
  --border: #dde5f0;
  --text: #0f172a;
  --muted: #475569;
  --accent: #0284c7;
  --accent-soft: rgba(2, 132, 199, 0.12);
  --accent-2: #4f46e5;
  --green: #059669;
  --amber: #d97706;
  --red: #dc2626;
  --ring-track: #e2e8f0;
  --topbar-bg: rgba(255, 255, 255, 0.90);
  --hero-bg: linear-gradient(135deg, #ffffff 0%, #eff6ff 60%, #eef2ff 100%);
  --takeaway-bg: rgba(5, 150, 105, 0.08);
  --takeaway-border: rgba(5, 150, 105, 0.28);
  --takeaway-text: #064e3b;
  --takeaway-strong: #047857;
  --shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.6;
  transition: background 0.2s ease, color 0.2s ease;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.topbar {
  position: sticky; top: 0; z-index: 50;
  background: var(--topbar-bg);
  backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
  padding: 11px 22px;
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
}
.brand { font-weight: 800; font-size: 1.05rem; letter-spacing: -0.02em; color: var(--text); }
.nav { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; font-size: 0.86rem; }
.nav a { color: var(--muted); padding: 5px 10px; border-radius: 8px; font-weight: 500; transition: all 0.14s ease; }
.nav a:hover, .nav a.active { color: var(--text); background: var(--surface-2); text-decoration: none; }
.theme-btn {
  padding: 5px 10px; border-radius: 8px; border: 1px solid var(--border);
  background: var(--surface-2); color: var(--text); font-size: 0.82rem; font-weight: 600;
  cursor: pointer; transition: border-color 0.15s ease;
}
.theme-btn:hover { border-color: var(--accent); }
.container { max-width: 1280px; margin: 0 auto; padding: 26px 22px 64px; }
.hero {
  background: var(--hero-bg);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 30px;
  margin-bottom: 24px;
  box-shadow: var(--shadow);
}
.hero h1 { margin: 0 0 8px; font-size: 1.95rem; letter-spacing: -0.025em; }
.hero p { margin: 0; color: var(--muted); max-width: 840px; }
.meta-row { margin-top: 16px; display: flex; gap: 10px; flex-wrap: wrap; font-size: 0.82rem; color: var(--muted); }
.pill {
  display: inline-flex; align-items: center; gap: 6px;
  background: var(--surface-2); border: 1px solid var(--border);
  padding: 4px 10px; border-radius: 999px; font-size: 0.79rem; font-weight: 500;
}
.pill.ok { border-color: rgba(16,185,129,0.42); color: var(--green); }
.pill.skip { border-color: rgba(245,158,11,0.42); color: var(--amber); }
.pill.fail { border-color: rgba(239,68,68,0.42); color: var(--red); }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
  gap: 14px;
  margin-bottom: 24px;
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px;
  box-shadow: var(--shadow);
}
.kpi .label { font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.kpi .val { font-size: 1.6rem; font-weight: 800; margin: 4px 0 2px; color: var(--text); }
.kpi .sub { font-size: 0.79rem; color: var(--muted); }
.section-title { font-size: 1.32rem; margin: 30px 0 14px; letter-spacing: -0.015em; border-bottom: 1px solid var(--border); padding-bottom: 8px; }
.domain-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 16px;
  margin-bottom: 26px;
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 20px;
  box-shadow: var(--shadow);
}
.card h3 { margin: 0 0 8px; font-size: 1.08rem; }
.card p { margin: 0 0 14px; color: var(--muted); font-size: 0.9rem; }
.card-links { display: flex; gap: 10px; flex-wrap: wrap; font-size: 0.84rem; }
.btn {
  display: inline-block; padding: 7px 13px; border-radius: 9px;
  background: var(--surface-2); border: 1px solid var(--border); color: var(--text); font-weight: 600;
}
.btn.primary { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }
.btn:hover { text-decoration: none; border-color: var(--accent); }
.analysis-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 22px;
  margin-bottom: 20px;
  box-shadow: var(--shadow);
}
.analysis-header {
  display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap;
  margin-bottom: 10px;
}
.analysis-header h3 { margin: 0; font-size: 1.15rem; }
.code-tag { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem; color: var(--accent-2); }
.highlights {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 16px;
  margin: 12px 0;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.8rem;
  max-height: 300px;
  overflow-y: auto;
}
.highlights ul { margin: 0; padding-left: 18px; }
.highlights li { margin: 3px 0; color: var(--text); }
.fig-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
  gap: 14px;
  margin-top: 14px;
}
.fig-box {
  background: var(--chart-bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px;
  text-align: center;
}
.fig-box img {
  max-width: 100%; height: auto; border-radius: 6px; cursor: zoom-in;
}
.fig-caption { font-size: 0.78rem; color: var(--muted); margin-top: 6px; word-break: break-word; }
table { width: 100%; border-collapse: collapse; font-size: 0.87rem; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; }
th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }
th { background: var(--surface-2); color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }
tr:last-child td { border-bottom: none; }
details { margin-top: 10px; }
summary { cursor: pointer; color: var(--muted); font-size: 0.84rem; }
pre.log { background: var(--chart-bg); padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 0.76rem; color: var(--muted); max-height: 360px; border: 1px solid var(--border); }
.explain-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 10px;
  margin: 12px 0;
}
.explain-item {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 12px 14px;
  font-size: 0.88rem;
}
.explain-label {
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--accent);
  margin-bottom: 4px;
}
.takeaway-box {
  background: var(--takeaway-bg);
  border: 1px solid var(--takeaway-border);
  border-radius: 10px;
  padding: 13px 16px;
  margin: 10px 0 14px;
  font-size: 0.92rem;
  color: var(--takeaway-text);
}
.takeaway-box strong { color: var(--takeaway-strong); }
.filter-bar {
  display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
  margin: 14px 0 20px;
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 10px; padding: 10px 14px;
}
.filter-bar input[type="search"] {
  flex: 1; min-width: 240px; padding: 8px 12px; border-radius: 8px;
  background: var(--surface-2); border: 1px solid var(--border); color: var(--text); font-size: 0.9rem;
}
.filter-bar input[type="search"]:focus { outline: none; border-color: var(--accent); }
.filter-count { font-size: 0.82rem; color: var(--muted); white-space: nowrap; }
.lightbox {
  display: none; position: fixed; inset: 0; z-index: 999;
  background: rgba(5, 8, 15, 0.92); backdrop-filter: blur(6px);
  align-items: center; justify-content: center; flex-direction: column; padding: 24px;
}
.lightbox.open { display: flex; }
.lightbox img { max-width: 94vw; max-height: 82vh; border-radius: 10px; border: 1px solid var(--border); box-shadow: 0 20px 60px rgba(0,0,0,0.65); }
.lightbox-cap { margin-top: 12px; color: #f8fafc; font-size: 0.92rem; text-align: center; max-width: 80vw; }
.lightbox-close {
  position: fixed; top: 18px; right: 24px; background: #1e293b; color: #fff;
  border: 1px solid #334155; border-radius: 999px; width: 38px; height: 38px;
  font-size: 1.2rem; cursor: pointer; display: flex; align-items: center; justify-content: center;
}
.lightbox-close:hover { border-color: var(--accent); color: var(--accent); }
.footer { margin-top: 48px; padding-top: 20px; border-top: 1px solid var(--border); color: var(--muted); font-size: 0.82rem; text-align: center; }
"""

THEME_SCRIPT = """
<script>
(function(){
  const root = document.documentElement;
  const saved = localStorage.getItem("fitness_lab_theme");
  if (saved === "light" || saved === "dark") root.setAttribute("data-theme", saved);
  const btn = document.getElementById("themeToggle");
  const syncLbl = () => {
    if (!btn) return;
    const isLight = root.getAttribute("data-theme") === "light";
    btn.textContent = isLight ? "🌙 Dark" : "☀️ Light";
  };
  syncLbl();
  if (btn) {
    btn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next);
      localStorage.setItem("fitness_lab_theme", next);
      syncLbl();
    });
  }
})();
</script>
"""

INTERACTIVE_UI_HTML = """
<div id="chartLightbox" class="lightbox" role="dialog" aria-modal="true" aria-label="Chart zoom viewer">
  <button class="lightbox-close" id="lightboxClose" aria-label="Close">×</button>
  <img id="lightboxImg" src="" alt="">
  <div class="lightbox-cap" id="lightboxCap"></div>
</div>
<script>
(function(){
  const input = document.getElementById('filterInput');
  const countEl = document.getElementById('filterCount');
  if (input) {
    const targetSel = input.getAttribute('data-target') || '.analysis-card';
    const items = Array.from(document.querySelectorAll(targetSel));
    const update = () => {
      const q = input.value.trim().toLowerCase();
      let shown = 0;
      items.forEach(el => {
        const match = !q || el.textContent.toLowerCase().includes(q);
        el.style.display = match ? '' : 'none';
        if (match) shown++;
      });
      if (countEl) countEl.textContent = shown + ' / ' + items.length + ' shown';
    };
    input.addEventListener('input', update);
    update();
  }
  const lb = document.getElementById('chartLightbox');
  const lbImg = document.getElementById('lightboxImg');
  const lbCap = document.getElementById('lightboxCap');
  const lbClose = document.getElementById('lightboxClose');
  if (lb && lbImg) {
    document.querySelectorAll('.fig-box a').forEach(a => {
      a.addEventListener('click', (e) => {
        const img = a.querySelector('img');
        if (!img) return;
        e.preventDefault();
        lbImg.src = img.src;
        lbImg.alt = img.alt || '';
        lbCap.textContent = img.alt || '';
        lb.classList.add('open');
      });
    });
    const close = () => lb.classList.remove('open');
    lbClose.addEventListener('click', close);
    lb.addEventListener('click', (e) => { if (e.target === lb) close(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });
  }
})();
</script>
""" + THEME_SCRIPT


GITHUB_REPO_URL = "https://github.com/geoffkip/fitness_lab"


def _notebook_html_href(notebook_rel: str) -> str:
    """Map ../notebooks/<stem>.ipynb to its GitHub-Pages-hosted HTML copy."""
    return f"notebooks/{Path(notebook_rel).stem}.html"


def _nav_html(active_slug: str, prefix: str = "") -> str:
    links = [
        f'<a href="{prefix}cockpit.html" class="' + ("active" if active_slug == "cockpit" else "") + '">🎯 Cockpit</a>',
        f'<a href="{prefix}index.html" class="' + ("active" if active_slug == "index" else "") + '">Overview</a>',
        f'<a href="{prefix}guide.html" class="' + ("active" if active_slug == "guide" else "") + '">📖 Guide</a>',
    ]
    for dom, meta in DOMAIN_META.items():
        if dom == "reporting":
            continue
        cls = "active" if active_slug == meta["slug"] else ""
        short_lbl = meta["title"].split(" ")[0].rstrip(",:")
        links.append(f'<a href="{prefix}{meta["slug"]}.html" class="{cls}">{meta["icon"]} {short_lbl}</a>')
    links.append('<button type="button" id="themeToggle" class="theme-btn" aria-label="Toggle light or dark theme">☀️ Light</button>')
    return (
        '<header class="topbar">'
        '<div class="brand">🧬 Fitness Lab</div>'
        f'<nav class="nav">{"".join(links)}</nav>'
        '</header>'
    )


def _md_to_simple_html(md_text: str) -> str:
    """Lightweight Markdown-to-HTML converter for Jupyter notebook markdown cells."""
    import re

    def inline_fmt(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)

        def _rewrite_link(m: re.Match[str]) -> str:
            label, href = m.group(1), m.group(2)
            if href == "../reports/GUIDE.md":
                href = "../guide.html"
            elif href in ("../reports/daily_brief.html", "../reports/daily_brief_report.html"):
                href = "../cockpit.html"
            elif href.startswith("../reports/"):
                href = "../" + href[len("../reports/"):]
            return f'<a href="{href}">{label}</a>'

        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _rewrite_link, s)
        return s

    out: list[str] = []
    in_list = False
    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not line:
            if in_list:
                out.append("</ul>")
                in_list = False
            continue
        if line.startswith("### "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{inline_fmt(line[4:])}</h3>")
        elif line.startswith("## "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h2>{inline_fmt(line[3:])}</h2>")
        elif line.startswith("# "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h1>{inline_fmt(line[2:])}</h1>")
        elif line.startswith(("- ", "* ")):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline_fmt(line[2:])}</li>")
        elif line.startswith("> "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f'<div class="takeaway-box">{inline_fmt(line[2:])}</div>')
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p>{inline_fmt(line)}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def _render_notebook_html(nb_path: Path, generated_at: str) -> str:
    """Render an executed .ipynb file into a themed, self-contained HTML page inside reports/notebooks/."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells") or []
    title = nb_path.stem.replace("_", " ").title()
    for c in cells:
        if c.get("cell_type") == "markdown":
            src = "".join(c.get("source") or [])
            for ln in src.splitlines():
                if ln.strip().startswith("# "):
                    title = ln.strip()[2:].strip()
                    break
            break

    cell_blocks: list[str] = []
    for idx, cell in enumerate(cells, start=1):
        ctype = cell.get("cell_type")
        src = "".join(cell.get("source") or [])
        if ctype == "markdown":
            if src.strip():
                cell_blocks.append(f'<div class="nb-md">{_md_to_simple_html(src)}</div>')
        elif ctype == "code":
            ec = cell.get("execution_count")
            in_lbl = f"In [{ec if ec is not None else idx}]"
            out_parts: list[str] = []
            for o in cell.get("outputs") or []:
                otype = o.get("output_type")
                if otype == "stream":
                    txt = "".join(o.get("text") or [])
                    if txt.strip():
                        out_parts.append(f'<pre class="nb-out">{html.escape(txt)}</pre>')
                elif otype in ("display_data", "execute_result"):
                    odata = o.get("data") or {}
                    if "image/png" in odata:
                        b64 = "".join(odata["image/png"]).replace("\n", "")
                        out_parts.append(
                            f'<div class="fig-box" style="margin-top:10px;">'
                            f'<a href="data:image/png;base64,{b64}">'
                            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(title)} chart {idx}" loading="lazy">'
                            f'</a><div class="fig-cap">Click chart to zoom · Cell {idx}</div></div>'
                        )
                    elif "text/html" in odata:
                        raw_h = "".join(odata["text/html"])
                        out_parts.append(f'<div class="nb-html-out">{raw_h}</div>')
                    elif "text/plain" in odata:
                        txt = "".join(odata["text/plain"])
                        if txt.strip() and not txt.strip().startswith("<Figure "):
                            out_parts.append(f'<pre class="nb-out">{html.escape(txt)}</pre>')
                elif otype == "error":
                    ename = o.get("ename", "Error")
                    evalue = o.get("evalue", "")
                    out_parts.append(f'<pre class="nb-out" style="color:var(--red);">{html.escape(f"{ename}: {evalue}")}</pre>')
            outputs_html = "".join(out_parts)
            cell_blocks.append(
                f"""
                <div class="nb-cell">
                  <div class="nb-in-lbl">{html.escape(in_lbl)}</div>
                  <pre class="nb-code"><code>{html.escape(src)}</code></pre>
                  {outputs_html}
                </div>
                """
            )

    gh_url = f"{GITHUB_REPO_URL}/blob/main/notebooks/{nb_path.name}"
    nb_css = """
.nb-md { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 18px 22px; margin-bottom: 14px; }
.nb-md h1, .nb-md h2, .nb-md h3 { margin: 0 0 8px; }
.nb-md p { margin: 6px 0; color: var(--text); }
.nb-md ul { margin: 6px 0 8px; padding-left: 20px; }
.nb-cell { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px; margin-bottom: 14px; box-shadow: var(--shadow); }
.nb-in-lbl { font-size: 0.72rem; font-weight: 700; color: var(--accent); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px; font-family: ui-monospace, monospace; }
.nb-code { background: var(--pre-bg); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; overflow-x: auto; font-size: 0.80rem; margin: 0; color: var(--text); }
.nb-out { background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; overflow-x: auto; font-size: 0.79rem; margin: 10px 0 0; color: var(--muted); max-height: 360px; }
.nb-html-out { overflow-x: auto; margin-top: 10px; }
"""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} — Fitness Lab Notebook</title>
  <style>{SHARED_CSS}\n{nb_css}</style>
</head>
<body>
  {_nav_html("notebooks", prefix="../")}
  <main class="container">
    <section class="hero" style="padding:24px 28px;margin-bottom:18px;">
      <h1 style="margin:0 0 6px;font-size:1.68rem;">📓 {html.escape(title)}</h1>
      <p style="margin:0;">Executed Jupyter notebook rendered with all charts and outputs for instant browser viewing.</p>
      <div class="meta-row">
        <span class="pill ok">{len(cells)} cells</span>
        <span class="pill">Updated {html.escape(generated_at)}</span>
        <a class="btn primary" href="{html.escape(gh_url)}" target="_blank" rel="noopener">View .ipynb on GitHub ↗</a>
        <a class="btn" href="../index.html">← Back to Overview</a>
        <a class="btn" href="../cockpit.html">🎯 Today&rsquo;s Cockpit</a>
      </div>
    </section>
    {"".join(cell_blocks)}
    <footer class="footer">
      Rendered from <code>notebooks/{html.escape(nb_path.name)}</code> by <code>fitness-health report</code>.
    </footer>
  </main>
  {INTERACTIVE_UI_HTML}
</body>
</html>
"""


def _status_pill(status: str) -> str:
    cls = "ok" if status == "success" else ("skip" if status == "skipped" else "fail")
    return f'<span class="pill {cls}">{html.escape(status.upper())}</span>'


def _render_domain_html(
    domain: str,
    runs: list[RunRecord],
    fig_map: dict[str, list[str]],
    settings: Settings,
    generated_at: str,
) -> str:
    meta = DOMAIN_META[domain]
    ok = sum(1 for r in runs if r.status == "success")
    figs = sum(len(fig_map.get(r.analysis_id, [])) for r in runs)

    cards_html = []
    for r in runs:
        rel_figs = fig_map.get(r.analysis_id, [])
        exp = MODULE_EXPLANATIONS.get(r.name)
        explain_block = ""
        if exp:
            explain_block = f"""
            <div class="explain-grid">
              <div class="explain-item"><div class="explain-label">Question Asked</div>{html.escape(exp.question)}</div>
              <div class="explain-item"><div class="explain-label">Data Used</div>{html.escape(exp.data)}</div>
              <div class="explain-item"><div class="explain-label">How the Model Works</div>{html.escape(exp.method)}</div>
            </div>
            <div class="takeaway-box"><strong>What the Results Mean:</strong> {html.escape(exp.interpretation)}</div>
            """
        else:
            explain_block = f'<p style="color:var(--muted);margin:6px 0 10px;font-size:0.9rem;">{html.escape(r.description)}</p>'

        hl_items = "".join(f"<li>{html.escape(h)}</li>" for h in r.highlights)
        hl_block = (
            f'<details><summary>Supporting technical metrics ({len(r.highlights)} lines)</summary>'
            f'<div class="highlights"><ul>{hl_items}</ul></div></details>'
            if hl_items
            else ""
        )

        fig_boxes = []
        for frel in rel_figs:
            cap = Path(frel).name.split("__", 1)[-1].replace("_", " ").replace(".png", "")
            fig_boxes.append(
                f'<div class="fig-box">'
                f'<a href="{html.escape(frel)}" target="_blank"><img src="{html.escape(frel)}" loading="lazy" alt="{html.escape(cap)}"></a>'
                f'<div class="fig-caption">{html.escape(cap)}</div>'
                f'</div>'
            )
        fig_block = f'<div class="fig-grid">{"".join(fig_boxes)}</div>' if fig_boxes else ""

        stdout_text = ""
        if r.stdout_path:
            sp = settings.repo_root / r.stdout_path
            if sp.exists():
                stdout_text = sp.read_text(errors="replace")[:12000]
        log_block = (
            f'<details><summary>Full raw console output ({len(stdout_text.splitlines())} lines)</summary>'
            f'<pre class="log">{html.escape(stdout_text)}</pre></details>'
            if stdout_text.strip()
            else ""
        )
        err_block = (
            f'<p style="color:var(--amber);font-size:0.84rem;">Note: {html.escape(r.stderr_tail)}</p>'
            if r.stderr_tail
            else ""
        )

        cards_html.append(f"""
        <article class="analysis-card" id="{html.escape(r.name)}">
          <div class="analysis-header">
            <div>
              <h3>{html.escape(r.title)}</h3>
              <div class="code-tag">{html.escape(r.module)}</div>
            </div>
            <div style="display:flex;gap:8px;align-items:center;">
              {_status_pill(r.status)}
              <span class="pill">{r.duration_sec:.1f}s</span>
              <span class="pill">{len(rel_figs)} fig(s)</span>
            </div>
          </div>
          {explain_block}
          {err_block}
          {fig_block}
          {hl_block}
          {log_block}
        </article>
        """)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(meta["title"])} — Fitness &amp; Health Analytics</title>
  <style>{SHARED_CSS}</style>
</head>
<body>
  {_nav_html(meta["slug"])}
  <main class="container">
    <section class="hero">
      <h1>{meta["icon"]} {html.escape(meta["title"])}</h1>
      <p>{html.escape(meta["summary"])}</p>
      <div class="meta-row">
        <span class="pill ok">{ok}/{len(runs)} modules succeeded</span>
        <span class="pill">{figs} charts generated</span>
        <span class="pill">Updated {html.escape(generated_at)}</span>
        <a class="btn primary" href="{html.escape(meta['slug'])}.md">View Markdown Report</a>
        <a class="btn" href="cockpit.html">🎯 Today's Cockpit</a>
        <a class="btn" href="guide.html">📖 Data &amp; Methods Guide</a>
        <a class="btn" href="{html.escape(_notebook_html_href(meta['notebook']))}">📓 Open Notebook</a>
      </div>
    </section>
    <div class="filter-bar">
      <input type="search" id="filterInput" data-target=".analysis-card" placeholder="Search {html.escape(meta['title'])} modules, metrics, or takeaways… (click any chart to zoom)">
      <span class="filter-count" id="filterCount"></span>
    </div>
    {"".join(cards_html)}
    <footer class="footer">
      Generated automatically by <code>fitness-health report</code> from structured outputs in <code>outputs/manifest.json</code>.
    </footer>
  </main>
  {INTERACTIVE_UI_HTML}
</body>
</html>
"""


def _render_domain_md(
    domain: str,
    runs: list[RunRecord],
    fig_map: dict[str, list[str]],
    generated_at: str,
) -> str:
    meta = DOMAIN_META[domain]
    ok = sum(1 for r in runs if r.status == "success")
    lines = [
        f"# {meta['icon']} {meta['title']}",
        "",
        f"> {meta['summary']}",
        "",
        f"- **Updated:** `{generated_at}`",
        f"- **Modules Succeeded:** `{ok}/{len(runs)}`",
        f"- **Interactive HTML Version:** [`{meta['slug']}.html`]({meta['slug']}.html)",
        "- **Plain-English Data & Methods Guide:** [`GUIDE.md`](GUIDE.md) · [`guide.html`](guide.html)",
        f"- **Companion Notebook:** [`{Path(meta['notebook']).name}`]({meta['notebook']})",
        "",
        "## Module Execution Summary",
        "",
        "| Module | Title | Status | Duration | Charts |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for r in runs:
        rel_figs = fig_map.get(r.analysis_id, [])
        lines.append(f"| `{r.name}` | [{r.title}](#{r.name.replace('_', '-')}) | `{r.status}` | {r.duration_sec:.1f}s | {len(rel_figs)} |")
    lines.append("")

    for r in runs:
        rel_figs = fig_map.get(r.analysis_id, [])
        exp = MODULE_EXPLANATIONS.get(r.name)
        lines.extend([
            "---",
            "",
            f"## {r.title}",
            "",
            f"**Module:** `{r.module}` | **Status:** `{r.status}` | **Duration:** `{r.duration_sec:.1f}s`",
            "",
        ])
        if exp:
            lines.extend([
                f"- **Question:** {exp.question}",
                f"- **Data Used:** {exp.data}",
                f"- **How the Model Works:** {exp.method}",
                "",
                f"> **What the Results Mean:** {exp.interpretation}",
                "",
            ])
        else:
            lines.extend([r.description, ""])
        if r.stderr_tail:
            lines.extend([f"> **Note:** `{r.stderr_tail[:300]}`", ""])
        if rel_figs:
            lines.append("### Generated Figures")
            lines.append("")
            for frel in rel_figs:
                cap = Path(frel).name.split("__", 1)[-1].replace("_", " ").replace(".png", "")
                lines.append(f"![{cap}]({frel})")
                lines.append("")
        if r.highlights:
            lines.extend([
                "<details>",
                f"<summary>Supporting technical metrics ({len(r.highlights[:18])} lines)</summary>",
                "",
            ])
            for h in r.highlights[:18]:
                lines.append(f"- `{h}`")
            lines.extend(["", "</details>", ""])
    return "\n".join(lines)


EXECUTIVE_SYNTHESIS: list[dict[str, Any]] = [
    {
        "title": "1. Causal Recovery & Stress Levers",
        "tag": "Causal Inference (n=1,509 days · 95k Journal Rows)",
        "takeaway": (
            "Hard running days causally lower next-morning WHOOP recovery by −4.10% pts (p < 0.0001) and raise RHR by +1.45 bpm (P>0 = 100%), "
            "whereas Strength days deliver a +1.75% pt next-day recovery lift. Extending sleep by +1 hr adds +1.23 ms HRV (p = 0.009) and improves "
            "running efficiency (p = 0.0008). Across 95k WHOOP Journal entries, social connection (+3.84%, z = 3.07) and vacation days (+2.81%) are "
            "the strongest positive recovery levers, while work video calls (−4.32% total / −4.68% direct autonomic) and WFH (−4.36%, z = −4.31) are the top stressors."
        ),
        "action": "Pair high-strain running with ≥7.5h sleep and active social decompression; schedule Strength (8–12 strain) on Yellow recovery days.",
    },
    {
        "title": "2. Training Budget Allocation & Cross-Training",
        "tag": "Health MMM (266 Weeks) & Counterfactuals",
        "takeaway": (
            "Bayesian Non-Negative MMM (HalfNormal priors) shows Running carries an 8.2-week aerobic adaptation half-life (α = 0.92) and Walking "
            "a 3.6-week half-life (α = 0.82). For a 6.0 hr/wk VO2 Max budget, the Bayesian optimum is 3.70h Running + 2.30h Walking (+0.60 VO2 pts "
            "per +0.5h marginal ROI). Cycling cross-training causally boosts running cadence by +1.69 spm (p < 0.0001, n = 732 runs) and preserves "
            "aerobic efficiency (+0.013 vs −0.019) across return-to-run gaps."
        ),
        "action": "Anchor aerobic VO2 Max growth on 3.0–3.7h/wk Running + 2.0–2.3h/wk Walking; keep 1–2h/wk Cycling & Strength for cadence and injury resilience.",
    },
    {
        "title": "3. Glycemic Control & Non-Invasive Glucose AI",
        "tag": "Dexcom Stelo CGM (37,444 Readings) & 2s Pixel HR",
        "takeaway": (
            "Baseline glycemic health is strong: 109.8 mg/dL mean glucose, 91.4% Time-in-Range (70–140 mg/dL), and 5.94% GMI. Meal sensitivity "
            "rankings isolate Rice/Noodles/Pasta (+52.8 mg/dL peak rise, +18.2 mg/dL excess above carb-matched expectation) and Liquid Sugar/Juice "
            "(+43.7 mg/dL) as the sharpest spikers. Daily Pixel Watch RHR tracks 24h mean glucose at r = +0.886 (p = 2.85e-17), enabling daily "
            "non-invasive LOOCV R² = +0.873 (MAE = 4.21 mg/dL) and 5-min 2s HR + nutrition MAE = 12.3–12.6 mg/dL."
        ),
        "action": "Buffer rice/pasta meals with protein, fiber, or a post-meal walk; use overnight Pixel RHR spikes (+2–3 bpm) as an early glycemic drift alert.",
    },
    {
        "title": "4. Adaptive Pacing Policy & Autonomic Regimes",
        "tag": "Offline RL (CQL / Safe CMDP) & Graph Analytics",
        "takeaway": (
            "Safe Constrained RL (CMDP, n = 1,499 transitions) favors Rest (<8 strain) or Moderate/Strength (8–12 strain) on Yellow/Red recovery days "
            "and reserves Hard (14.5+ strain) workouts for Green readiness. Dynamic health networks confirm a tight autonomic core (Rec↔HRV +0.84, "
            "RHR↔HRV −0.65, Rec↔RHR −0.62) where 3 PCA axes explain 63.4% of total physiological variance."
        ),
        "action": "Let morning HRV + RHR deviation gate daily intensity: Green → aerobic/hard intervals; Yellow → moderate lift/zone-2; Red → recovery walk/rest.",
    },
    {
        "title": "5. Sensor Calibration, Workout Timing, Race Potential & Sleep",
        "tag": "3-Wearable Audit · 984 Runs · 1,142 Workout Days",
        "takeaway": (
            "On exact same-day overlaps (n = 17), Garmin & Pixel VO2 Max agree tightly (r = +0.808, MAE = 0.19) — the recent 52.6 vs 48.2 gap is purely timing (Oct 6 vs Dec 5). "
            "Workout Timing analysis shows steady speed from 6 AM–8 PM, but later training imposes a clear overnight tax (+0.097 bpm RHR/hr on run days, p = 0.0014; 8 PM+ cuts recovery −5.4%, REM −10.5 min, and slows pace +16.5 sec/mi). "
            "Estimated LT pace is 8:44/mi (19:48 5K / 1:30:53 Half VDOT potential), and ≥80% bedtime consistency causally adds +7.4 min total sleep."
        ),
        "action": "Schedule hard/long runs in the Morning (6–12) or Midday (12–3), keep a hard 8 PM workout cutoff, and lock bedtime consistency ≥80%.",
    },
    {
        "title": "6. Optimal Meal Playbook & Live Illness Early-Warning",
        "tag": "617 Scored Meals · 18 Illness Episodes",
        "takeaway": (
            "Personal Meal Health Scoring ranks Chobani yogurt + berries (78.5), home-cooked chicken bowl (82.8; 44g P, 11g fiber), seared salmon (80.0–80.4), "
            "and chocolate protein shake (82.6; only +4.7 mg/dL CGM spike) as top repeatable meals. Same-day illness detection reaches ROC-AUC 0.725 "
            "(Day 0: +0.47 bpm RHR, −2.36 ms HRV → Day +1: +1.36 bpm RHR, −5.53 ms HRV). Live Dec 23 status is green: 70% recovery, 40 bpm RHR, 26.5% illness risk (LOW)."
        ),
        "action": "Default to the top-80 meal rotation on heavy training days; cut intensity immediately when same-day illness risk crosses 50% or RHR jumps ≥+2 bpm.",
    },
]


def _render_index_html(
    kpis: dict[str, Any],
    runs: list[RunRecord],
    fig_map: dict[str, list[str]],
    generated_at: str,
) -> str:
    m = kpis.get("metrics", {})
    ov = kpis.get("overview", {})
    ok = sum(1 for r in runs if r.status == "success")
    skipped = sum(1 for r in runs if r.status == "skipped")
    failed = len(runs) - ok - skipped
    total_figs = sum(len(fig_map.get(r.analysis_id, [])) for r in runs)

    def fmt(val: Any, suffix: str = "") -> str:
        if val is None:
            return "—"
        return f"{val}{suffix}"

    kpi_cards = [
        ("Total DB Records", f"{ov.get('total_rows', 0):,}", f"{len(ov.get('tables', {}))} tables ({ov.get('size_mb', 0)} MB)"),
        ("WHOOP Avg Recovery", fmt(m.get("whoop_avg_recovery"), "%"), f"30d: {fmt(m.get('whoop_30d_recovery'), '%')} · Green {fmt(m.get('whoop_green_pct'), '%')}"),
        ("WHOOP HRV / RHR", f"{fmt(m.get('whoop_avg_hrv'))} ms", f"RHR {fmt(m.get('whoop_avg_rhr'))} bpm · Sleep {fmt(m.get('whoop_avg_sleep_hrs'))}h"),
        ("VO2 Max (Blended)", fmt(m.get("blended_vo2_latest")), f"Avg {fmt(m.get('blended_vo2_avg'))} · 🏆 Peak {fmt(m.get('vo2_highest_peak'))} (Garmin {fmt(m.get('garmin_vo2_peak'))} / Pixel {fmt(m.get('pixel_vo2_peak'))})"),
        ("Stelo CGM Mean", fmt(m.get("cgm_mean_mgdl"), " mg/dL"), f"TIR 70–140: {fmt(m.get('cgm_tir_70_140_pct'), '%')} · GMI {fmt(m.get('cgm_gmi'), '%')}"),
        ("Nutrition & Journal", f"{m.get('nutrition_entries', 0):,} meals", f"Avg {fmt(m.get('nutrition_avg_kcal'), ' kcal')} · {m.get('journal_rows', 0):,} journal rows"),
        ("Analytics Pipeline", f"{ok}/{len(runs)} Passed", f"{total_figs} charts · {skipped} skipped · {failed} failed"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="label">{label}</div><div class="val">{val}</div><div class="sub">{sub}</div></div>'
        for label, val, sub in kpi_cards
    )

    synth_cards = "".join(
        f"""
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
            <h3 style="margin:0;">{html.escape(item["title"])}</h3>
            <span class="pill">{html.escape(item["tag"])}</span>
          </div>
          <p style="color:var(--text);font-size:0.92rem;margin-bottom:10px;">{html.escape(item["takeaway"])}</p>
          <div style="background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.28);border-radius:8px;padding:10px 12px;font-size:0.86rem;color:#a7f3d0;">
            <strong>Actionable Protocol:</strong> {html.escape(item["action"])}
          </div>
        </div>
        """
        for item in EXECUTIVE_SYNTHESIS
    )

    domain_cards = []
    for dom, meta in DOMAIN_META.items():
        if dom == "reporting":
            continue
        dom_runs = [r for r in runs if r.domain == dom]
        dom_ok = sum(1 for r in dom_runs if r.status == "success")
        dom_figs = sum(len(fig_map.get(r.analysis_id, [])) for r in dom_runs)
        sample_exp = next(
            (MODULE_EXPLANATIONS[r.name].interpretation for r in dom_runs if r.status == "success" and r.name in MODULE_EXPLANATIONS),
            "",
        )
        hl_snippet = (
            f'<div class="takeaway-box" style="margin:10px 0 14px;padding:10px 12px;font-size:0.84rem;">{html.escape(sample_exp[:230])}…</div>'
            if sample_exp else ""
        )
        domain_cards.append(f"""
        <div class="card">
          <h3>{meta["icon"]} {html.escape(meta["title"])}</h3>
          <p>{html.escape(meta["summary"])}</p>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px;">
            <span class="pill ok">{dom_ok}/{len(dom_runs)} passed</span>
            <span class="pill">{dom_figs} charts</span>
          </div>
          {hl_snippet}
          <div class="card-links">
            <a class="btn primary" href="{meta['slug']}.html">HTML Report</a>
            <a class="btn" href="{meta['slug']}.md">Markdown</a>
            <a class="btn" href="{html.escape(_notebook_html_href(meta['notebook']))}">📓 Notebook</a>
          </div>
        </div>
        """)

    # Registry table rows
    rows_html = []
    for r in runs:
        meta = DOMAIN_META.get(r.domain, {"slug": "index"})
        row_href = "cockpit.html" if r.domain == "reporting" else f"{meta['slug']}.html#{html.escape(r.name)}"
        rel_figs = fig_map.get(r.analysis_id, [])
        exp = MODULE_EXPLANATIONS.get(r.name)
        summary_cell = exp.interpretation if exp else (r.highlights[0] if r.highlights else "—")
        rows_html.append(
            f"<tr>"
            f"<td><span class='pill'>{html.escape(r.domain)}</span></td>"
            f"<td><a href='{row_href}'><strong>{html.escape(r.title)}</strong></a><br><span class='code-tag'>{html.escape(r.name)}</span></td>"
            f"<td>{_status_pill(r.status)}</td>"
            f"<td>{r.duration_sec:.1f}s</td>"
            f"<td>{len(rel_figs)}</td>"
            f"<td style='font-size:0.83rem;color:var(--text);'>{html.escape(summary_cell[:190])}{'…' if len(summary_cell) > 190 else ''}</td>"
            f"</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Executive Health Analytics Dashboard</title>
  <style>{SHARED_CSS}</style>
</head>
<body>
  {_nav_html("index")}
  <main class="container">
    <section class="hero">
      <h1>Personal Fitness &amp; Health Analytics</h1>
      <p>Production multi-wearable intelligence platform unifying WHOOP, Garmin, Google Health / Pixel Watch (2-second HR), Dexcom Stelo CGM, and Macroscope nutrition into automated causal inference, Marketing Mix Modeling, predictive ML/SHAP, and glycemic AI reports.</p>
      <div class="meta-row">
        <span class="pill ok">Live SQLite Multi-Wearable Warehouse</span>
        <span class="pill">{ok}/{len(runs)} Analyses Executed</span>
        <span class="pill">{total_figs} Visual Charts</span>
        <span class="pill">Generated {html.escape(generated_at)}</span>
        <a class="btn primary" href="cockpit.html">🎯 Open Today's Daily Cockpit</a>
        <a class="btn" href="guide.html">📖 Plain-English Guide</a>
        <a class="btn" href="SUMMARY.md">Master Markdown Summary</a>
      </div>
    </section>

    <section class="kpi-grid">{kpi_html}</section>

    <h2 class="section-title">Executive Findings &amp; Actionable Protocol</h2>
    <section class="domain-grid">{synth_cards}</section>

    <h2 class="section-title">Analytics Domains &amp; Reports</h2>
    <section class="domain-grid">{"".join(domain_cards)}</section>

    <h2 class="section-title">Complete Analysis Execution Registry (Plain-English Takeaways)</h2>
    <div class="filter-bar">
      <input type="search" id="filterInput" data-target="#registryTable tbody tr" placeholder="Filter all {len(runs)} analyses by domain, model, metric, or plain-English takeaway…">
      <span class="filter-count" id="filterCount"></span>
    </div>
    <table id="registryTable">
      <thead>
        <tr>
          <th>Domain</th>
          <th>Analysis Module</th>
          <th>Status</th>
          <th>Runtime</th>
          <th>Charts</th>
          <th>Plain-English Takeaway</th>
        </tr>
      </thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>

    <footer class="footer">
      Built with <code>fitness-health</code> · Structured outputs stored in <code>outputs/manifest.json</code> · Executed notebooks in <code>notebooks/</code>
    </footer>
  </main>
  {INTERACTIVE_UI_HTML}
</body>
</html>
"""


def _render_guide_html(generated_at: str) -> str:
    n_modules = len(MODULE_EXPLANATIONS)
    src_cards = "".join(
        f"""
        <div class="card">
          <h3>{html.escape(s["source"])}</h3>
          <div class="pill" style="margin-bottom:10px;">{html.escape(s["coverage"])}</div>
          <p style="color:var(--text);margin-bottom:8px;"><strong>What it measures:</strong> {html.escape(s["what_it_measures"])}</p>
          <p style="color:var(--muted);margin:0;"><strong>Why it matters:</strong> {html.escape(s["why_it_matters"])}</p>
        </div>
        """
        for s in DATA_SOURCES_GUIDE
    )

    glossary_rows = "".join(
        f"""
        <tr>
          <td><strong>{html.escape(g["term"])}</strong></td>
          <td><span class="pill">{html.escape(g["category"])}</span></td>
          <td style="color:var(--text);">{html.escape(g["plain_english"])}</td>
        </tr>
        """
        for g in METHODS_GLOSSARY
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Plain-English Data, Methods &amp; Metrics Guide — Fitness Lab</title>
  <style>{SHARED_CSS}</style>
</head>
<body>
  {_nav_html("guide")}
  <main class="container">
    <section class="hero">
      <h1>📖 Plain-English Data, Methods &amp; Metrics Guide</h1>
      <p>No econometrics or machine-learning background required. This guide explains every wearable data stream in <code>health.db</code> and translates all causal inference, Marketing Mix Modeling, CGM, reinforcement learning, and statistical terms used across the {n_modules} analysis modules.</p>
      <div class="meta-row">
        <span class="pill ok">{len(DATA_SOURCES_GUIDE)} Wearable Data Sources</span>
        <span class="pill">{len(METHODS_GLOSSARY)} Plain-English Concepts</span>
        <span class="pill">Updated {html.escape(generated_at)}</span>
        <a class="btn primary" href="cockpit.html">🎯 Open Today's Cockpit</a>
        <a class="btn" href="GUIDE.md">View Markdown Guide</a>
        <a class="btn" href="index.html">Back to Executive Dashboard</a>
      </div>
    </section>

    <h2 class="section-title">1. Wearable &amp; Health Data Sources</h2>
    <section class="domain-grid">{src_cards}</section>

    <h2 class="section-title">2. Plain-English Methods &amp; Metrics Glossary</h2>
    <div class="filter-bar">
      <input type="search" id="filterInput" data-target="#glossaryTable tbody tr" placeholder="Search glossary terms (e.g., DML, MMM, HRV, CGM, Bland-Altman, RL)…">
      <span class="filter-count" id="filterCount"></span>
    </div>
    <table id="glossaryTable">
      <thead>
        <tr>
          <th style="width:26%;">Method / Metric</th>
          <th style="width:18%;">Category</th>
          <th>What It Means in Plain English</th>
        </tr>
      </thead>
      <tbody>{glossary_rows}</tbody>
    </table>

    <footer class="footer">
      Generated automatically by <code>fitness-health report</code> · Companion guide to all {n_modules} modules in <code>reports/</code>.
    </footer>
  </main>
  {INTERACTIVE_UI_HTML}
</body>
</html>
"""


def _render_guide_md(generated_at: str) -> str:
    n_modules = len(MODULE_EXPLANATIONS)
    lines = [
        "# 📖 Plain-English Data, Methods & Metrics Guide",
        "",
        f"> **Updated:** `{generated_at}` | **Interactive HTML Version:** [`guide.html`](guide.html) | **Daily Cockpit:** [`cockpit.html`](cockpit.html) | **Executive Dashboard:** [`index.html`](index.html)",
        "",
        f"No econometrics or machine-learning background required. This guide explains every wearable data source in `health.db` and translates every statistical, causal, CGM, MMM, and AI concept used across our {n_modules} analysis modules.",
        "",
        "## 1. Wearable & Health Data Sources",
        "",
    ]
    for s in DATA_SOURCES_GUIDE:
        lines.extend([
            f"### {s['source']}",
            f"- **Coverage:** {s['coverage']}",
            f"- **What it measures:** {s['what_it_measures']}",
            f"- **Why it matters:** {s['why_it_matters']}",
            "",
        ])
    lines.extend([
        "## 2. Plain-English Methods & Metrics Glossary",
        "",
        "| Method / Metric | Category | What It Means in Plain English |",
        "| :--- | :--- | :--- |",
    ])
    for g in METHODS_GLOSSARY:
        lines.append(f"| **{g['term']}** | `{g['category']}` | {g['plain_english']} |")
    lines.append("")
    return "\n".join(lines)


def _render_master_summary_md(
    kpis: dict[str, Any],
    runs: list[RunRecord],
    fig_map: dict[str, list[str]],
    generated_at: str,
) -> str:
    m = kpis.get("metrics", {})
    ov = kpis.get("overview", {})
    ok = sum(1 for r in runs if r.status == "success")
    total_figs = sum(len(fig_map.get(r.analysis_id, [])) for r in runs)

    lines = [
        "# Fitness Lab — Master Findings Summary",
        "",
        f"> **Generated:** `{generated_at}` | **Executed Analyses:** `{ok}/{len(runs)}` | **Generated Charts:** `{total_figs}` | **Database Rows:** `{ov.get('total_rows', 0):,}`",
        "",
        "## Executive Findings & Actionable Protocol",
        "",
    ]
    for item in EXECUTIVE_SYNTHESIS:
        lines.extend([
            f"### {item['title']} — _{item['tag']}_",
            "",
            item["takeaway"],
            "",
            f"> **Actionable Protocol:** {item['action']}",
            "",
        ])

    lines.extend([
        "## Interactive Reports, Daily Cockpit, Guide & Executed Notebooks",
        "",
        "- **🎯 Today's Daily Cockpit (Morning / Post-Run / Evening + Simulators):** [`reports/cockpit.html`](cockpit.html)",
        "- **Executive HTML Dashboard (67-Module Archive):** [`reports/index.html`](index.html)",
        "- **Plain-English Data, Methods & Metrics Guide:** [`reports/GUIDE.md`](GUIDE.md) · [`reports/guide.html`](guide.html)",
        "",
        "| Domain | HTML Report | Markdown Report | Executed Notebook | Passed | Charts |",
        "| :--- | :--- | :--- | :--- | :---: | :---: |",
    ])
    for dom, meta in DOMAIN_META.items():
        if dom == "reporting":
            continue
        dom_runs = [r for r in runs if r.domain == dom]
        dom_ok = sum(1 for r in dom_runs if r.status == "success")
        dom_figs = sum(len(fig_map.get(r.analysis_id, [])) for r in dom_runs)
        nb_name = Path(meta["notebook"]).name
        lines.append(
            f"| {meta['icon']} {meta['title']} | [`{meta['slug']}.html`]({meta['slug']}.html) | "
            f"[`{meta['slug']}.md`]({meta['slug']}.md) | [`{nb_name}`]({meta['notebook']}) | "
            f"{dom_ok}/{len(dom_runs)} | {dom_figs} |"
        )

    lines.extend([
        "",
        "## Live Multi-Wearable Snapshot (`health.db`)",
        "",
        "| Metric | Value | Context |",
        "| :--- | :---: | :--- |",
        f"| WHOOP Recovery Score | **{m.get('whoop_avg_recovery', '—')}%** | 30d avg: {m.get('whoop_30d_recovery', '—')}% · Green days: {m.get('whoop_green_pct', '—')}% ({m.get('whoop_days', 0):,} days) |",
        f"| WHOOP HRV / RHR | **{m.get('whoop_avg_hrv', '—')} ms / {m.get('whoop_avg_rhr', '—')} bpm** | 30d HRV: {m.get('whoop_30d_hrv', '—')} ms · Sleep avg: {m.get('whoop_avg_sleep_hrs', '—')} h |",
        f"| VO2 Max (Garmin + Pixel Blended) | **{m.get('blended_vo2_latest', '—')}** (all-time avg **{m.get('blended_vo2_avg', '—')}**) | 🏆 Highest Peak: **{m.get('vo2_highest_peak', '—')}** (Garmin peak **{m.get('garmin_vo2_peak', '—')}** / latest {m.get('garmin_vo2_latest', '—')} · Pixel peak **{m.get('pixel_vo2_peak', '—')}** / avg {m.get('pixel_vo2_avg', '—')}) · {m.get('activities_total', 0):,} activities |",
        f"| Dexcom Stelo CGM | **{m.get('cgm_mean_mgdl', '—')} mg/dL** | TIR (70–140): {m.get('cgm_tir_70_140_pct', '—')}% · GMI: {m.get('cgm_gmi', '—')}% ({m.get('cgm_readings', 0):,} readings across {m.get('cgm_days', 0)} days) |",
        f"| Nutrition Logs | **{m.get('nutrition_entries', 0):,} meals** | {m.get('nutrition_days', 0)} days · Avg {m.get('nutrition_avg_kcal', '—')} kcal, {m.get('nutrition_avg_protein_g', '—')}g protein, {m.get('nutrition_avg_fiber_g', '—')}g fiber |",
        f"| WHOOP Journal | **{m.get('journal_rows', 0):,} entries** | {m.get('journal_days', 0):,} days across {m.get('journal_questions', 0)} tracked habits |",
        "",
        "## Plain-English Takeaways by Module",
        "",
    ])

    for dom, meta in DOMAIN_META.items():
        dom_runs = [r for r in runs if r.domain == dom and r.status == "success"]
        if not dom_runs:
            continue
        lines.append(f"### {meta['icon']} {meta['title']}")
        lines.append("")
        for r in dom_runs:
            exp = MODULE_EXPLANATIONS.get(r.name)
            if exp:
                lines.append(f"- **{r.title}** (`{r.name}`): {exp.interpretation}")
            elif r.highlights:
                lines.append(f"- **{r.title}** (`{r.name}`): `{r.highlights[0]}`")
        lines.append("")

    return "\n".join(lines)


def generate_all_reports(settings: Settings | None = None) -> list[str]:
    """Generate executive dashboard, interactive simulator, plain-English guide, per-domain HTML/Markdown reports, and JSON summary."""
    settings = settings or get_settings()
    settings.ensure_dirs()
    store = OutputStore(settings)
    runs = store.list_runs()
    kpis = compute_live_kpis(settings)
    fig_map = _copy_figures_for_reports(runs, settings)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    written: list[str] = []

    # Save machine-readable summary
    summary_dir = settings.output_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_json = summary_dir / "kpis_and_findings.json"
    summary_json.write_text(
        json.dumps(
            {
                "generated_at": generated_at,
                "kpis": kpis,
                "stats": store.summary_stats(),
                "domains": {
                    dom: [
                        {
                            "name": r.name,
                            "title": r.title,
                            "status": r.status,
                            "duration_sec": r.duration_sec,
                            "figures": fig_map.get(r.analysis_id, []),
                            "plain_english": MODULE_EXPLANATIONS[r.name].interpretation if r.name in MODULE_EXPLANATIONS else r.description,
                            "highlights": r.highlights[:10],
                        }
                        for r in runs
                        if r.domain == dom
                    ]
                    for dom in DOMAIN_META
                },
            },
            indent=2,
        )
        + "\n"
    )
    written.append(str(summary_json))

    # Executive HTML dashboard + Master Markdown summary
    index_html = settings.reports_dir / "index.html"
    index_html.write_text(_render_index_html(kpis, runs, fig_map, generated_at))
    written.append(str(index_html))

    summary_md = settings.reports_dir / "SUMMARY.md"
    summary_md.write_text(_render_master_summary_md(kpis, runs, fig_map, generated_at))
    written.append(str(summary_md))

    # Unified Daily Cockpit (Morning, Intraday/Post-Run, Evening + Simulators)
    cockpit_html = settings.reports_dir / "cockpit.html"
    cockpit_html.write_text(
        build_cockpit_html(
            nav_html=_nav_html("cockpit"),
            shared_css=SHARED_CSS,
            generated_at=generated_at,
            settings=settings,
            theme_script=THEME_SCRIPT,
        )
    )
    written.append(str(cockpit_html))

    # Plain-English Data, Methods & Metrics Guide (HTML & Markdown)
    guide_html = settings.reports_dir / "guide.html"
    guide_html.write_text(_render_guide_html(generated_at))
    written.append(str(guide_html))

    guide_md = settings.reports_dir / "GUIDE.md"
    guide_md.write_text(_render_guide_md(generated_at))
    written.append(str(guide_md))

    # Per-domain HTML & Markdown reports (skip redundant daily_brief_report wrapper; absorbed into cockpit.html)
    for dom, meta in DOMAIN_META.items():
        if dom == "reporting":
            continue
        dom_runs = [r for r in runs if r.domain == dom]
        if not dom_runs:
            continue
        html_path = settings.reports_dir / f"{meta['slug']}.html"
        html_path.write_text(_render_domain_html(dom, dom_runs, fig_map, settings, generated_at))
        written.append(str(html_path))

        md_path = settings.reports_dir / f"{meta['slug']}.md"
        md_path.write_text(_render_domain_md(dom, dom_runs, fig_map, generated_at))
        written.append(str(md_path))

    # Render executed Jupyter notebooks to styled HTML inside reports/notebooks/ for GitHub Pages
    if settings.notebooks_dir.exists():
        nb_out_dir = settings.reports_dir / "notebooks"
        nb_out_dir.mkdir(parents=True, exist_ok=True)
        for nb_path in sorted(settings.notebooks_dir.glob("*.ipynb")):
            nb_html_path = nb_out_dir / f"{nb_path.stem}.html"
            nb_html_path.write_text(_render_notebook_html(nb_path, generated_at), encoding="utf-8")
            written.append(str(nb_html_path))

    return written
