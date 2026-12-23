"""Production configuration and path resolution for fitness_health."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking upwards for pyproject.toml or .git."""
    env_root = os.environ.get("FITNESS_HEALTH_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / "pyproject.toml").exists() or (candidate / ".git").exists():
            return candidate
    return Path.cwd().resolve()


@dataclass(frozen=True)
class Settings:
    """Centralized, environment-overridable paths and runtime settings."""

    repo_root: Path
    db_path: Path
    token_dir: Path
    output_dir: Path
    reports_dir: Path
    notebooks_dir: Path
    timezone: str

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        (self.reports_dir / "figures").mkdir(parents=True, exist_ok=True)
        self.notebooks_dir.mkdir(parents=True, exist_ok=True)

    def run_dir(self, domain: str, analysis_name: str) -> Path:
        path = self.output_dir / "runs" / domain / analysis_name
        (path / "figures").mkdir(parents=True, exist_ok=True)
        return path


def _resolve_db_path(repo_root: Path) -> Path:
    if env_db := os.environ.get("HEALTH_DB_PATH"):
        return Path(env_db).expanduser().resolve()
    local_db = repo_root / "health.db"
    if local_db.exists():
        return local_db
    home_db = Path.home() / "health.db"
    if home_db.exists():
        return home_db
    return local_db


def get_settings() -> Settings:
    """Build Settings from environment variables with sensible repo-relative defaults."""
    repo_root = find_repo_root()
    db_path = _resolve_db_path(repo_root)
    token_dir = Path(
        os.environ.get("HEALTH_TOKEN_DIR", str(Path.home() / ".health_tokens"))
    ).expanduser()
    output_dir = Path(
        os.environ.get("HEALTH_OUTPUT_DIR", str(repo_root / "outputs"))
    ).expanduser()
    reports_dir = Path(
        os.environ.get("HEALTH_REPORTS_DIR", str(repo_root / "reports"))
    ).expanduser()
    notebooks_dir = Path(
        os.environ.get("HEALTH_NOTEBOOKS_DIR", str(repo_root / "notebooks"))
    ).expanduser()
    tz = os.environ.get("HEALTH_SYNC_TZ", "America/New_York")
    return Settings(
        repo_root=repo_root,
        db_path=db_path,
        token_dir=token_dir,
        output_dir=output_dir,
        reports_dir=reports_dir,
        notebooks_dir=notebooks_dir,
        timezone=tz,
    )


def get_db_path() -> str:
    return str(get_settings().db_path)


def get_artifact_dir(domain: str = "general", analysis_name: str = "misc") -> str:
    """Return output directory for charts/artifacts, honoring HEALTH_ARTIFACT_DIR if set."""
    if override := os.environ.get("HEALTH_ARTIFACT_DIR"):
        p = Path(override).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return str(p)
    p = get_settings().run_dir(domain, analysis_name) / "figures"
    p.mkdir(parents=True, exist_ok=True)
    return str(p)
