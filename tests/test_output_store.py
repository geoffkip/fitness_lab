"""Tests for structured OutputStore persistence and highlight extraction."""

from fitness_health.config import Settings
from fitness_health.output_store import OutputStore, RunRecord, extract_highlights


def test_extract_highlights_filters_noise():
    stdout = "\n".join([
        "====================",
        "Saved /tmp/plot.png",
        "Model XGBoost: R2 = 0.742, RMSE = 4.18 mg/dL, p < 0.001",
        "Optimal weekly running budget: 3.4 hrs/wk -> VO2 Max +1.8",
        "--------------------",
    ])
    hl = extract_highlights(stdout)
    assert len(hl) == 2
    assert any("R2 = 0.742" in line for line in hl)
    assert any("Optimal weekly running" in line for line in hl)


def test_output_store_roundtrip(tmp_path):
    settings = Settings(
        repo_root=tmp_path,
        db_path=tmp_path / "health.db",
        token_dir=tmp_path / "tokens",
        output_dir=tmp_path / "outputs",
        reports_dir=tmp_path / "reports",
        notebooks_dir=tmp_path / "notebooks",
        timezone="America/New_York",
    )
    store = OutputStore(settings)
    rec = RunRecord(
        analysis_id="causal.demo",
        domain="causal",
        name="demo",
        module="fitness_health.causal.demo",
        title="Demo Causal",
        description="Test run",
        tier="core",
        status="success",
        ran_at="2026-12-23T00:00:00Z",
        duration_sec=1.25,
        exit_code=0,
        figures=["outputs/runs/causal/demo/figures/fig1.png"],
        highlights=["ATE = +4.2% recovery (p < 0.01)"],
    )
    saved = store.save_run(rec, stdout="ATE = +4.2% recovery (p < 0.01)\n")
    assert saved.stdout_path.endswith("stdout.txt")

    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0].analysis_id == "causal.demo"

    stats = store.summary_stats()
    assert stats["total_runs"] == 1
    assert stats["by_status"]["success"] == 1
    assert stats["total_figures"] == 1
