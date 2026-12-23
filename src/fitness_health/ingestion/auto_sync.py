#!/usr/bin/env python3
"""Background daemon to automatically sync health.db at 09:00 and 20:00 America/New_York (past 7 days)."""

import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from fitness_health.config import get_settings

TZ = ZoneInfo(os.environ.get("HEALTH_SYNC_TZ", "America/New_York"))
SCHEDULE_HOURS = (9, 20)  # 9:00 AM and 8:00 PM local time
SYNC_DAYS = int(os.environ.get("HEALTH_SYNC_DAYS", "7"))
LOG_PATH = os.environ.get("HEALTH_AUTO_SYNC_LOG", str(get_settings().output_dir / "auto_sync.log"))


def log(msg: str) -> None:
    line = f"[{datetime.now(TZ).isoformat()}] {msg}\n"
    with open(LOG_PATH, "a") as f:
        f.write(line)
    print(line, end="", flush=True)


def next_run_time(now: datetime) -> datetime:
    candidates = []
    for day_offset in (0, 1):
        d = (now + timedelta(days=day_offset)).date()
        for hour in SCHEDULE_HOURS:
            dt = datetime(d.year, d.month, d.day, hour, 0, 0, tzinfo=TZ)
            if dt > now:
                candidates.append(dt)
    return min(candidates)


def run_cycle(send_email: bool = True) -> None:
    log(f"Starting scheduled sync (--days {SYNC_DAYS}, send_email={send_email})...")
    res = subprocess.run(
        [sys.executable, "-m", "fitness_health.ingestion.sync_health", "--days", str(SYNC_DAYS)],
        capture_output=True,
        text=True,
    )
    if res.stdout:
        log("sync_health stdout: " + res.stdout.strip().replace("\n", " | "))
    if res.stderr:
        log("sync_health stderr: " + res.stderr.strip().replace("\n", " | "))

    brief_cmd = [sys.executable, "-m", "fitness_health.reporting.daily_brief"]
    if not send_email:
        brief_cmd.append("--no-email")
    brief_res = subprocess.run(brief_cmd, capture_output=True, text=True)
    if brief_res.stdout:
        log("daily_brief: " + brief_res.stdout.strip())


def main() -> None:
    log(f"Auto-sync daemon started (schedule=09:00 & 20:00 {TZ.key}, email=09:00 only, days={SYNC_DAYS})")
    nxt = next_run_time(datetime.now(TZ))
    log(f"Next sync scheduled for {nxt.isoformat()}")
    while True:
        now = datetime.now(TZ)
        if now >= nxt:
            try:
                run_cycle(send_email=(nxt.hour == 9))
            except Exception as e:
                log(f"Cycle error: {type(e).__name__}: {e}")
            nxt = next_run_time(datetime.now(TZ))
            log(f"Next sync scheduled for {nxt.isoformat()}")
        time.sleep(30)


if __name__ == "__main__":
    main()
