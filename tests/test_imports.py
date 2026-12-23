"""Verify all Python modules under src/fitness_health parse cleanly and CLI/registry are consistent."""

import ast
from pathlib import Path

from fitness_health.cli import build_parser
from fitness_health.config import find_repo_root
from fitness_health.reporting.runner import ANALYSIS_REGISTRY


def test_all_src_modules_valid_syntax():
    src_root = find_repo_root() / "src" / "fitness_health"
    py_files = list(src_root.rglob("*.py"))
    assert len(py_files) >= 70
    for f in py_files:
        ast.parse(f.read_text(errors="replace"), filename=str(f))


def test_all_registered_modules_exist_on_disk():
    src_root = find_repo_root() / "src"
    seen_ids = set()
    for spec in ANALYSIS_REGISTRY:
        assert spec.analysis_id not in seen_ids, f"Duplicate analysis_id: {spec.analysis_id}"
        seen_ids.add(spec.analysis_id)
        mod_file = src_root / Path(*spec.module.split(".")).with_suffix(".py")
        assert mod_file.exists(), f"Missing registered module file: {mod_file}"


def test_cli_parser_subcommands():
    parser = build_parser()
    args = parser.parse_args(["info"])
    assert args.command == "info"
    args_run = parser.parse_args(["run", "--core", "--workers", "2"])
    assert args_run.core is True
    assert args_run.workers == 2
