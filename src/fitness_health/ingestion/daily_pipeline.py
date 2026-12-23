#!/usr/bin/env python3
"""Production daily automation pipeline: sync wearables -> daily brief -> illness risk -> optional Drive backup."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

from fitness_health.config import get_settings
from fitness_health.reporting.runner import run_analyses


def backup_db_to_gdrive(db_path: str, file_id: str | None = None) -> bool:
    """Update existing health.db on Google Drive (or upload if no file_id provided)."""
    if not shutil.which("gdrive"):
        print("[pipeline] gdrive CLI not found on PATH; skipping Google Drive backup.")
        return False
    target_id = file_id or os.environ.get("HEALTH_DB_GDRIVE_ID", "")
    if target_id:
        cmd = ["gdrive", "mutate", "update", target_id, db_path]
    else:
        cmd = ["gdrive", "mutate", "upload", db_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        print(f"[pipeline] Backed up {db_path} to Google Drive.")
        return True
    print(f"[pipeline] Google Drive backup warning: {res.stderr.strip()}")
    return False


def run_daily_pipeline(
    days: int = 7,
    backup_drive: bool = False,
    drive_file_id: str | None = None,
    send_email: bool = False,
    rebuild_reports: bool = True,
) -> dict[str, object]:
    """Execute the complete daily refresh pipeline."""
    settings = get_settings()
    summary: dict[str, object] = {"db_path": str(settings.db_path), "steps": {}}

    # 1. Sync latest wearable data
    print(f"[pipeline] Step 1/4: Syncing last {days} days across WHOOP, Garmin & Google Health...")
    sync_proc = subprocess.run(
        [sys.executable, "-m", "fitness_health.ingestion.sync_health", "--db", str(settings.db_path), "--days", str(days)],
        capture_output=True,
        text=True,
    )
    summary["steps"]["sync"] = {
        "exit_code": sync_proc.returncode,
        "output": sync_proc.stdout.strip(),
    }
    print(sync_proc.stdout.strip())

    # 2. Run Daily Brief + 48h Illness Early-Warning
    print("[pipeline] Step 2/4: Running Daily Brief & 48h Illness Early-Warning...")
    recs = run_analyses(
        modules=["daily_brief", "run_illness_early_warning"],
        workers=2,
        settings=settings,
    )
    summary["steps"]["analyses"] = {r.analysis_id: r.status for r in recs}

    if send_email:
        subprocess.run(
            [sys.executable, "-m", "fitness_health.reporting.daily_brief", "--db", str(settings.db_path)],
            check=False,
        )

    # 3. Rebuild HTML/Markdown reports & interactive simulator
    if rebuild_reports:
        print("[pipeline] Step 3/4: Regenerating executive HTML/Markdown reports & simulator...")
        from fitness_health.reporting.report_generator import generate_all_reports

        paths = generate_all_reports(settings)
        summary["steps"]["reports"] = len(paths)

    # 4. Optional Google Drive backup
    if backup_drive:
        print("[pipeline] Step 4/4: Backing up health.db to Google Drive...")
        summary["steps"]["gdrive_backup"] = backup_db_to_gdrive(str(settings.db_path), drive_file_id)
    else:
        print("[pipeline] Step 4/4: Google Drive backup skipped (pass --backup-drive to enable).")
        summary["steps"]["gdrive_backup"] = "skipped"

    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily wearable sync, brief, illness risk check & optional Drive backup")
    parser.add_argument("--days", type=int, default=7, help="Days of recent data to sync")
    parser.add_argument("--backup-drive", action="store_true", help="Upload/update health.db on Google Drive")
    parser.add_argument("--drive-file-id", default=None, help="Existing Google Drive file ID to update in place")
    parser.add_argument("--send-email", action="store_true", help="Send Daily Brief email via SMTP")
    parser.add_argument("--no-reports", action="store_true", help="Skip regenerating HTML/Markdown reports")
    args = parser.parse_args()
    run_daily_pipeline(
        days=args.days,
        backup_drive=args.backup_drive,
        drive_file_id=args.drive_file_id,
        send_email=args.send_email,
        rebuild_reports=not args.no_reports,
    )


if __name__ == "__main__":
    main()
