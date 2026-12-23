"""Fitness & Health Analytics — modular production package."""

from fitness_health.config import Settings, get_artifact_dir, get_db_path, get_settings

__all__ = ["Settings", "get_settings", "get_db_path", "get_artifact_dir"]
__version__ = "1.0.0"
