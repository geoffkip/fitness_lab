"""Unified production CLI for fitness_health."""

from __future__ import annotations

import argparse
import json
import sys

from fitness_health.config import get_settings
from fitness_health.db import get_database_overview
from fitness_health.output_store import OutputStore
from fitness_health.reporting.runner import ANALYSIS_REGISTRY, run_analyses


def cmd_info(_args: argparse.Namespace) -> int:
    settings = get_settings()
    overview = get_database_overview(settings.db_path)
    store = OutputStore(settings)
    stats = store.summary_stats()

    print("=== Fitness & Health Analytics Environment ===")
    print(f"Repo root:   {settings.repo_root}")
    print(f"Database:    {overview['path']} ({'FOUND' if overview['exists'] else 'MISSING'})")
    if overview["exists"]:
        print(f"DB size:     {overview['size_mb']} MB | Total rows: {overview['total_rows']:,}")
        print("\nTables:")
        for t, meta in overview["tables"].items():
            span = f"{meta['min_date']} .. {meta['max_date']}" if meta["min_date"] else "-"
            print(f"  {t:24s} {meta['rows']:>10,} rows  ({span})")
    print(f"\nRegistered analyses: {len(ANALYSIS_REGISTRY)}")
    print(f"Recorded runs:       {stats['total_runs']} ({stats['by_status']}), {stats['total_figures']} figures")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    specs = ANALYSIS_REGISTRY
    if args.domain:
        specs = [s for s in specs if s.domain == args.domain]
    if args.tier:
        specs = [s for s in specs if s.tier == args.tier]
    for s in specs:
        print(f"{s.domain:12s} | {s.tier:12s} | {s.name:36s} | {s.title}")
    print(f"\nTotal: {len(specs)} modules")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    from fitness_health.ingestion.sync_health import main as sync_main

    argv = ["sync_health", "--db", str(get_settings().db_path), "--days", str(args.days)]
    if args.all:
        argv.append("--all")
    sys.argv = argv
    sync_main()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    tiers = None
    if args.core:
        tiers = ["core"]
    elif args.tier:
        tiers = args.tier
    records = run_analyses(
        domains=args.domain,
        modules=args.module,
        tiers=tiers,
        workers=args.workers,
        resume=args.resume,
    )
    if args.json:
        print(json.dumps([r.to_dict() for r in records], indent=2))
    return 0


def cmd_report(_args: argparse.Namespace) -> int:
    from fitness_health.reporting.report_generator import generate_all_reports

    paths = generate_all_reports()
    print("Generated reports:")
    for p in paths:
        print(f"  - {p}")
    return 0


def cmd_notebooks(args: argparse.Namespace) -> int:
    from fitness_health.reporting.notebook_builder import build_all_notebooks

    paths = build_all_notebooks(execute=not args.no_execute)
    print("Generated notebooks:")
    for p in paths:
        print(f"  - {p}")
    return 0


def cmd_brief(args: argparse.Namespace) -> int:
    from fitness_health.reporting.daily_brief import main as brief_main

    argv = ["daily_brief", "--db", str(get_settings().db_path)]
    if args.no_email:
        argv.append("--no-email")
    sys.argv = argv
    brief_main()
    return 0


def cmd_demo_db(args: argparse.Namespace) -> int:
    from fitness_health.ingestion.demo_db import create_demo_database

    out = create_demo_database(args.out, days=args.days)
    print(f"Created privacy-free synthetic demo database at {out} ({args.days} days)")
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    from fitness_health.ingestion.daily_pipeline import run_daily_pipeline

    run_daily_pipeline(
        days=args.days,
        backup_drive=args.backup_drive,
        drive_file_id=args.drive_file_id,
        send_email=args.send_email,
        rebuild_reports=not args.no_reports,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fitness-health",
        description="Production CLI for Fitness Lab (Personal Multi-Wearable Health Analytics)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show database stats, paths, and recorded run summary")
    p_info.set_defaults(func=cmd_info)

    p_list = sub.add_parser("list", help="List registered analysis modules")
    p_list.add_argument("--domain", help="Filter by domain (causal, mmm, glucose, physiology, modeling, reporting)")
    p_list.add_argument("--tier", help="Filter by tier (core, extended, snapshot, optional_dep)")
    p_list.set_defaults(func=cmd_list)

    p_sync = sub.add_parser("sync", help="Sync latest data from WHOOP, Garmin, and Google Health")
    p_sync.add_argument("--days", type=int, default=7, help="Number of recent days to sync")
    p_sync.add_argument("--all", action="store_true", help="Backfill all available history")
    p_sync.set_defaults(func=cmd_sync)

    p_run = sub.add_parser("run", help="Run analysis modules and store structured outputs")
    p_run.add_argument("--domain", action="append", help="Domain(s) to run (repeatable)")
    p_run.add_argument("--module", action="append", help="Specific module name(s) to run (repeatable)")
    p_run.add_argument("--tier", action="append", help="Tier(s) to run (core, extended, snapshot, optional_dep)")
    p_run.add_argument("--core", action="store_true", help="Shortcut for --tier core")
    p_run.add_argument("--resume", action="store_true", help="Skip analyses already marked success in manifest")
    p_run.add_argument("--workers", type=int, default=4, help="Parallel worker count")
    p_run.add_argument("--json", action="store_true", help="Print JSON summary of run records")
    p_run.set_defaults(func=cmd_run)

    p_rep = sub.add_parser("report", help="Generate executive, simulator, guide, and domain HTML & Markdown reports")
    p_rep.set_defaults(func=cmd_report)

    p_nb = sub.add_parser("notebooks", help="Build and execute Jupyter notebooks for every domain")
    p_nb.add_argument("--no-execute", action="store_true", help="Generate notebooks without executing cells")
    p_nb.set_defaults(func=cmd_notebooks)

    p_brief = sub.add_parser("brief", help="Generate Daily Health Brief (Markdown & HTML)")
    p_brief.add_argument("--no-email", action="store_true", help="Skip SMTP email send")
    p_brief.set_defaults(func=cmd_brief)

    p_demo = sub.add_parser("demo-db", help="Generate a privacy-free synthetic demo SQLite database")
    p_demo.add_argument("--out", default="demo_health.db", help="Output SQLite file path")
    p_demo.add_argument("--days", type=int, default=180, help="Synthetic days to generate")
    p_demo.set_defaults(func=cmd_demo_db)

    p_pipe = sub.add_parser("pipeline", help="Run automated daily sync, brief, illness risk check & optional Drive backup")
    p_pipe.add_argument("--days", type=int, default=7, help="Days of recent data to sync")
    p_pipe.add_argument("--backup-drive", action="store_true", help="Back up health.db to Google Drive")
    p_pipe.add_argument("--drive-file-id", default=None, help="Existing Google Drive file ID to update")
    p_pipe.add_argument("--send-email", action="store_true", help="Email Daily Health Brief via SMTP")
    p_pipe.add_argument("--no-reports", action="store_true", help="Skip regenerating HTML/Markdown reports")
    p_pipe.set_defaults(func=cmd_pipeline)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
