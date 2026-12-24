"""Tests for HTML/Markdown report generation and JSON-aware highlight extraction."""

import json
import sqlite3

from fitness_health.config import Settings
from fitness_health.output_store import OutputStore, RunRecord, extract_highlights
from fitness_health.reporting.report_generator import generate_all_reports


def test_extract_highlights_parses_json_stdout():
    payload = json.dumps({
        "Running_Day_RHR": {"post_mean": 1.45, "p_gt_0": 99.8, "n": 1200},
        "Sleep_HRV": {"post_mean": 3.12, "p_gt_0": 96.4},
    })
    hl = extract_highlights(payload)
    assert len(hl) == 2
    assert any("Running_Day_RHR" in x and "post_mean=1.45" in x for x in hl)
    assert any("Sleep_HRV" in x and "post_mean=3.12" in x for x in hl)


def test_generate_all_reports_end_to_end(tmp_path):
    db = tmp_path / "health.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE daily_whoop (date TEXT PRIMARY KEY, recovery_score REAL, recovery_zone TEXT, "
            "rhr_bpm REAL, hrv_rmssd_ms REAL, sleep_duration_min REAL, day_strain REAL)"
        )
        conn.execute("INSERT INTO daily_whoop VALUES ('2026-12-20', 78.0, 'green', 40.0, 140.0, 420.0, 12.5)")
        conn.execute("CREATE TABLE daily_garmin (date TEXT PRIMARY KEY, vo2_max REAL)")
        conn.execute("INSERT INTO daily_garmin VALUES ('2026-12-20', 49.0)")
        conn.execute("CREATE TABLE activities (id TEXT PRIMARY KEY, activity_type TEXT)")
        conn.execute("INSERT INTO activities VALUES ('1', 'running')")
        conn.execute("CREATE TABLE google_data_points (id TEXT PRIMARY KEY, data_type TEXT, date TEXT, value_num REAL)")
        conn.execute("INSERT INTO google_data_points VALUES ('1', 'blood-glucose', '2026-12-20', 105.0)")
        conn.execute(
            "CREATE TABLE nutrition_logs (id TEXT PRIMARY KEY, source TEXT, date TEXT, calories REAL, "
            "protein_g REAL, carbs_g REAL, fiber_g REAL)"
        )
        conn.execute("INSERT INTO nutrition_logs VALUES ('1', 'macroscope', '2026-12-20', 2200.0, 110.0, 220.0, 28.0)")
        conn.execute("CREATE TABLE whoop_journal (date TEXT, question TEXT, answered_yes INTEGER)")
        conn.execute("INSERT INTO whoop_journal VALUES ('2026-12-20', 'Hydrated?', 1)")
        conn.execute("CREATE TABLE sync_state (source TEXT PRIMARY KEY, last_sync_at TEXT, status TEXT, notes TEXT)")

    settings = Settings(
        repo_root=tmp_path,
        db_path=db,
        token_dir=tmp_path / "tokens",
        output_dir=tmp_path / "outputs",
        reports_dir=tmp_path / "reports",
        notebooks_dir=tmp_path / "notebooks",
        timezone="America/New_York",
    )
    store = OutputStore(settings)
    fig = settings.run_dir("causal", "demo_causal") / "figures" / "demo.png"
    fig.write_bytes(b"\x89PNG\r\n\x1a\n")
    rec = RunRecord(
        analysis_id="causal.demo_causal",
        domain="causal",
        name="demo_causal",
        module="fitness_health.causal.demo_causal",
        title="Demo Causal",
        description="Unit test causal run",
        tier="core",
        status="success",
        ran_at="2026-12-23T00:00:00Z",
        duration_sec=0.5,
        exit_code=0,
        figures=["outputs/runs/causal/demo_causal/figures/demo.png"],
        highlights=["ATE = +2.5% recovery (p = 0.004)"],
    )
    store.save_run(rec, stdout="ATE = +2.5% recovery (p = 0.004)\n")

    written = generate_all_reports(settings)
    assert any(p.endswith("index.html") for p in written)
    assert any(p.endswith("SUMMARY.md") for p in written)
    assert any(p.endswith("cockpit.html") for p in written)
    assert not any(p.endswith("simulator.html") for p in written)
    assert any(p.endswith("guide.html") for p in written)
    assert any(p.endswith("GUIDE.md") for p in written)
    assert any(p.endswith("causal_inference.html") for p in written)
    assert any(p.endswith("causal_inference.md") for p in written)
    assert (tmp_path / "reports" / "figures" / "causal" / "demo_causal__demo.png").exists()
    summary_text = (tmp_path / "reports" / "SUMMARY.md").read_text()
    assert "2200.0 kcal" in summary_text
    assert "ATE = +2.5%" in summary_text
    cockpit_html = (tmp_path / "reports" / "cockpit.html").read_text()
    assert "Fitness Lab Daily Cockpit" in cockpit_html
    for tab in ("morning", "intraday", "form", "trends", "evening"):
        assert f'data-tab="{tab}"' in cockpit_html
    assert "Nutrition Score" in cockpit_html
    assert 'id="themeToggle"' in cockpit_html
    assert "renderFormChart()" in cockpit_html
    assert "renderHistoricTrends()" in cockpit_html
    assert "daily_journal" not in cockpit_html

    # Validate every inline <script> block in cockpit.html parses cleanly with Node.js if available
    import re
    import shutil
    import subprocess

    if shutil.which("node"):
        scripts = re.findall(r"<script>(.*?)</script>", cockpit_html, flags=re.S)
        assert len(scripts) >= 2
        for idx, js in enumerate(scripts):
            js_file = tmp_path / f"cockpit_{idx}.js"
            js_file.write_text(js)
            res = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
            assert res.returncode == 0, f"JS syntax error in script #{idx}: {res.stderr}"

    causal_html = (tmp_path / "reports" / "causal_inference.html").read_text()
    assert 'id="filterInput"' in causal_html
    assert 'id="chartLightbox"' in causal_html
    assert 'id="themeToggle"' in causal_html


def test_create_demo_database(tmp_path):
    from fitness_health.db import get_database_overview
    from fitness_health.ingestion.demo_db import create_demo_database

    demo_db = create_demo_database(tmp_path / "demo_health.db", days=30, seed=7)
    assert demo_db.exists()
    ov = get_database_overview(demo_db)
    assert ov["exists"] is True
    assert ov["total_rows"] > 1000
    for tbl in ("daily_whoop", "daily_garmin", "daily_google", "activities", "nutrition_logs", "whoop_journal", "google_data_points"):
        assert ov["tables"][tbl]["rows"] > 0, f"Expected synthetic rows in {tbl}"
    assert "pixel_hr_2s" in ov["tables"]


def test_all_registered_modules_have_plain_english_explanations():
    from fitness_health.reporting.explanations import (
        DATA_SOURCES_GUIDE,
        METHODS_GLOSSARY,
        MODULE_EXPLANATIONS,
    )
    from fitness_health.reporting.runner import ANALYSIS_REGISTRY

    reg_names = {s.name for s in ANALYSIS_REGISTRY}
    assert len(reg_names) == 67
    assert reg_names == set(MODULE_EXPLANATIONS.keys())
    for name, exp in MODULE_EXPLANATIONS.items():
        assert exp.question and exp.data and exp.method and exp.interpretation, f"Incomplete explanation for {name}"
    assert len(DATA_SOURCES_GUIDE) >= 5
    assert len(METHODS_GLOSSARY) >= 15


def test_notebook_html_rendering_and_links(tmp_path):
    from fitness_health.reporting.report_generator import _render_notebook_html

    nb_file = tmp_path / "04_health_mmm_and_habit_optimization.ipynb"
    nb_file.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "markdown",
                        "source": [
                            "# 04 — Health MMM\n\n",
                            "See [Guide](../reports/GUIDE.md) and [Report](../reports/health_mmm.html).",
                        ],
                    },
                    {
                        "cell_type": "code",
                        "execution_count": 1,
                        "source": ["print('ok')"],
                        "outputs": [
                            {"output_type": "display_data", "data": {"image/png": "iVBORw0KGgo="}},
                        ],
                    },
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        )
    )
    rendered = _render_notebook_html(nb_file, "2026-12-24 00:00 UTC")
    assert 'href="../guide.html"' in rendered
    assert 'href="../health_mmm.html"' in rendered
    assert "../reports/" not in rendered
    assert "data:image/png;base64,iVBORw0KGgo=" in rendered

