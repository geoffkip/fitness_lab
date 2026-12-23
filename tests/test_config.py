"""Tests for centralized configuration and path resolution."""

from pathlib import Path

from fitness_health.config import find_repo_root, get_artifact_dir, get_settings


def test_find_repo_root_contains_pyproject():
    root = find_repo_root()
    assert (root / "pyproject.toml").exists()
    assert (root / "src" / "fitness_health").is_dir()


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("HEALTH_DB_PATH", str(tmp_path / "custom.db"))
    monkeypatch.setenv("HEALTH_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("HEALTH_REPORTS_DIR", str(tmp_path / "rep"))
    monkeypatch.setenv("HEALTH_ARTIFACT_DIR", str(tmp_path / "art"))

    s = get_settings()
    assert s.db_path == (tmp_path / "custom.db").resolve()
    assert s.output_dir == tmp_path / "out"
    assert s.reports_dir == tmp_path / "rep"
    assert Path(get_artifact_dir("causal", "demo")) == tmp_path / "art"
    assert (tmp_path / "art").is_dir()
