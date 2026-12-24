#!/usr/bin/env python3
"""Sync health data from Garmin, Whoop, and Google Health into health.db."""
import argparse
import base64
import hashlib
import json
import os
import secrets
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from fitness_health.config import get_db_path, get_settings

DB_PATH = get_db_path()
TOKEN_DIR = str(get_settings().token_dir)

WHOOP_BASE = "https://api.prod.whoop.com/developer"
GOOGLE_HEALTH_BASE = "https://googlehealth.googleapis.com/v1"
GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/googlehealth.profile.readonly",
    "https://www.googleapis.com/auth/googlehealth.settings.readonly",
    "https://www.googleapis.com/auth/googlehealth.activity_and_fitness.readonly",
    "https://www.googleapis.com/auth/googlehealth.health_metrics_and_measurements.readonly",
    "https://www.googleapis.com/auth/googlehealth.sleep.readonly",
    "https://www.googleapis.com/auth/googlehealth.nutrition.readonly",
]


def get_local_tz() -> ZoneInfo:
    """Resolve active sync timezone from HEALTH_SYNC_TZ (defaults to America/New_York)."""
    return ZoneInfo(os.environ.get("HEALTH_SYNC_TZ", "America/New_York"))


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def update_sync_state(conn: sqlite3.Connection, source: str, status: str, notes: str = "") -> None:
    conn.execute(
        """
        INSERT INTO sync_state (source, last_sync_at, status, notes)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(source) DO UPDATE SET
            last_sync_at = excluded.last_sync_at,
            status = excluded.status,
            notes = excluded.notes
        """,
        (source, utc_now_iso(), status, notes),
    )
    conn.commit()


def http_get_json(url: str, headers: Dict[str, str], max_retries: int = 5) -> Any:
    import time
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < max_retries - 1:
                retry_after = e.headers.get("Retry-After")
                wait_s = int(retry_after) if (retry_after and retry_after.isdigit()) else (2 ** attempt) * 5
                time.sleep(min(wait_s, 65))
                continue
            raise


def http_post_form(url: str, data: Dict[str, str]) -> Any:
    encoded = urllib.parse.urlencode(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=encoded,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "health-sync/1.0",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Whoop Sync
# ---------------------------------------------------------------------------

def _get_whoop_token() -> str:
    token = os.environ.get("WHOOP_ACCESS_TOKEN", "")
    refresh_tok = os.environ.get("WHOOP_REFRESH_TOKEN", "")
    token_file = os.path.join(TOKEN_DIR, "whoop_token.json")
    tokens: Dict[str, Any] = {}
    if os.path.exists(token_file):
        with open(token_file) as f:
            tokens = json.load(f)
            token = tokens.get("access_token", token)
            refresh_tok = tokens.get("refresh_token", refresh_tok)

    if token:
        req = urllib.request.Request(
            f"{WHOOP_BASE}/v2/user/profile/basic",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "health-sync/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10):
                return token
        except urllib.error.HTTPError as e:
            if e.code != 401 or not refresh_tok:
                raise
    elif not refresh_tok:
        raise RuntimeError("No WHOOP token or WHOOP_REFRESH_TOKEN found")

    refreshed = http_post_form(
        "https://api.prod.whoop.com/oauth/oauth2/token",
        {
            "grant_type": "refresh_token",
            "refresh_token": refresh_tok,
            "client_id": os.environ.get("WHOOP_CLIENT_ID", ""),
            "client_secret": os.environ.get("WHOOP_CLIENT_SECRET_RAW", ""),
            "scope": "offline",
        },
    )
    tokens.update(refreshed)
    os.makedirs(TOKEN_DIR, exist_ok=True)
    with open(token_file, "w") as f:
        json.dump(tokens, f, indent=2)
    return tokens["access_token"]


def _whoop_paginate(base_url: str, headers: Dict[str, str], max_pages: int = 200) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    next_token: Optional[str] = None
    for _ in range(max_pages):
        sep = "&" if "?" in base_url else "?"
        url = f"{base_url}{sep}nextToken={urllib.parse.quote(next_token)}" if next_token else base_url
        data = http_get_json(url, headers)
        batch = data.get("records", [])
        records.extend(batch)
        next_token = data.get("next_token")
        if not next_token or not batch:
            break
    return records


def sync_whoop(conn: sqlite3.Connection, days: int = 30, all_history: bool = False) -> int:
    try:
        token = _get_whoop_token()
    except Exception as e:
        update_sync_state(conn, "whoop", "auth_error", str(e))
        print(f"[whoop] Auth/API error: {e}")
        return 0

    headers = {"Authorization": f"Bearer {token}", "User-Agent": "health-sync/1.0"}
    start_dt = "2018-01-01T00:00:00Z" if all_history else (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        cycles = _whoop_paginate(f"{WHOOP_BASE}/v2/cycle?start={start_dt}&limit=25", headers)
    except urllib.error.HTTPError as e:
        update_sync_state(conn, "whoop", "auth_error", f"HTTP {e.code} {e.reason}")
        print(f"[whoop] Auth/API error: HTTP {e.code} {e.reason}")
        return 0

    count = 0
    for c in cycles:
        start = c.get("start", "")
        date_str = start[:10] if start else None
        if not date_str:
            continue
        score = c.get("score") or {}
        conn.execute(
            """
            INSERT INTO daily_whoop (date, day_strain, energy_burned_kj, raw_json, updated_at)
            VALUES (?, ?, ?, ?, datetime('now'))
            ON CONFLICT(date) DO UPDATE SET
                day_strain = excluded.day_strain,
                energy_burned_kj = excluded.energy_burned_kj,
                raw_json = excluded.raw_json,
                updated_at = datetime('now')
            """,
            (date_str, score.get("strain"), score.get("kilojoule"), json.dumps(c)),
        )
        count += 1

    # Recoveries (v2)
    rec_count = 0
    try:
        recoveries = _whoop_paginate(f"{WHOOP_BASE}/v2/recovery?start={start_dt}&limit=25", headers)
        for r in recoveries:
            date_str = (r.get("created_at") or "")[:10]
            if not date_str:
                continue
            sc = r.get("score") or {}
            rec = sc.get("recovery_score")
            zone = "green" if (rec is not None and rec >= 67) else ("yellow" if (rec is not None and rec >= 34) else "red")
            conn.execute(
                """
                INSERT INTO daily_whoop (date, recovery_score, recovery_zone, rhr_bpm, hrv_rmssd_ms, spo2_pct, skin_temp_c, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(date) DO UPDATE SET
                    recovery_score = excluded.recovery_score,
                    recovery_zone = excluded.recovery_zone,
                    rhr_bpm = excluded.rhr_bpm,
                    hrv_rmssd_ms = excluded.hrv_rmssd_ms,
                    spo2_pct = excluded.spo2_pct,
                    skin_temp_c = excluded.skin_temp_c,
                    updated_at = datetime('now')
                """,
                (
                    date_str,
                    rec,
                    zone if rec is not None else None,
                    sc.get("resting_heart_rate"),
                    sc.get("hrv_rmssd_milli"),
                    sc.get("spo2_percentage"),
                    sc.get("skin_temp_celsius"),
                ),
            )
            rec_count += 1
    except urllib.error.HTTPError as e:
        print(f"[whoop] Recovery error: HTTP {e.code}")

    # Sleep (v2)
    sleep_count = 0
    try:
        sleeps = _whoop_paginate(f"{WHOOP_BASE}/v2/activity/sleep?start={start_dt}&limit=25", headers)
        for s in sleeps:
            if s.get("nap"):
                continue
            date_str = (s.get("end") or s.get("start") or "")[:10]
            if not date_str:
                continue
            sc = s.get("score") or {}
            stage = sc.get("stage_summary") or {}
            rem_min = round((stage.get("total_rem_sleep_time_milli") or 0) / 60000.0, 1)
            deep_min = round((stage.get("total_slow_wave_sleep_time_milli") or 0) / 60000.0, 1)
            light_min = round((stage.get("total_light_sleep_time_milli") or 0) / 60000.0, 1)
            awake_min = round((stage.get("total_awake_time_milli") or 0) / 60000.0, 1)
            in_bed_min = round((stage.get("total_in_bed_time_milli") or 0) / 60000.0, 1)
            sleep_min = round(rem_min + deep_min + light_min, 1)
            restorative_pct = round(((rem_min + deep_min) / sleep_min) * 100.0, 1) if sleep_min > 0 else None
            conn.execute(
                """
                INSERT INTO daily_whoop (
                    date, respiratory_rate, sleep_duration_min, sleep_efficiency_pct,
                    sleep_performance_pct, rem_min, deep_min, light_min, awake_min,
                    restorative_sleep_pct, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(date) DO UPDATE SET
                    respiratory_rate = excluded.respiratory_rate,
                    sleep_duration_min = excluded.sleep_duration_min,
                    sleep_efficiency_pct = excluded.sleep_efficiency_pct,
                    sleep_performance_pct = excluded.sleep_performance_pct,
                    rem_min = excluded.rem_min,
                    deep_min = excluded.deep_min,
                    light_min = excluded.light_min,
                    awake_min = excluded.awake_min,
                    restorative_sleep_pct = excluded.restorative_sleep_pct,
                    updated_at = datetime('now')
                """,
                (
                    date_str,
                    sc.get("respiratory_rate"),
                    sleep_min if sleep_min > 0 else in_bed_min,
                    sc.get("sleep_efficiency_percentage"),
                    sc.get("sleep_performance_percentage"),
                    rem_min,
                    deep_min,
                    light_min,
                    awake_min,
                    restorative_pct,
                ),
            )
            sleep_count += 1
    except urllib.error.HTTPError as e:
        print(f"[whoop] Sleep error: HTTP {e.code}")

    # Workouts (v2)
    workout_count = 0
    try:
        local_tz = get_local_tz()
        workouts = _whoop_paginate(f"{WHOOP_BASE}/v2/activity/workout?start={start_dt}&limit=25", headers)
        for w in workouts:
            wid = str(w.get("id"))
            start = w.get("start", "")
            end = w.get("end", "")
            if start and start.endswith("Z"):
                date_str = datetime.fromisoformat(start.replace("Z", "+00:00")).astimezone(local_tz).strftime("%Y-%m-%d")
            else:
                date_str = start[:10]
            if not date_str:
                continue
            sport = w.get("sport_name") or str(w.get("sport_id", "workout"))
            sc = w.get("score") or {}
            dur_min = None
            if start and end:
                try:
                    t0 = datetime.fromisoformat(start.replace("Z", "+00:00"))
                    t1 = datetime.fromisoformat(end.replace("Z", "+00:00"))
                    dur_min = round((t1 - t0).total_seconds() / 60.0, 2)
                except Exception:
                    pass
            conn.execute(
                """
                INSERT INTO activities (id, source, source_id, date, start_time, end_time, activity_type, duration_min, avg_hr, max_hr, calories, whoop_strain, hr_zones_json, raw_json, updated_at)
                VALUES (?, 'whoop', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(id) DO UPDATE SET
                    activity_type = excluded.activity_type,
                    duration_min = excluded.duration_min,
                    avg_hr = excluded.avg_hr,
                    max_hr = excluded.max_hr,
                    calories = excluded.calories,
                    whoop_strain = excluded.whoop_strain,
                    hr_zones_json = excluded.hr_zones_json,
                    raw_json = excluded.raw_json,
                    updated_at = datetime('now')
                """,
                (
                    f"whoop:{wid}",
                    wid,
                    date_str,
                    start,
                    end,
                    sport,
                    dur_min,
                    sc.get("average_heart_rate"),
                    sc.get("max_heart_rate"),
                    (sc.get("kilojoule") or 0) * 0.239006 if sc.get("kilojoule") else None,
                    sc.get("strain"),
                    json.dumps(sc.get("zone_durations")) if sc.get("zone_durations") else None,
                    json.dumps(w),
                ),
            )
            workout_count += 1
    except urllib.error.HTTPError as e:
        print(f"[whoop] Workout error: HTTP {e.code}")

    conn.commit()
    update_sync_state(conn, "whoop", "ok", f"Synced {count} cycles, {rec_count} recoveries, {sleep_count} sleeps, {workout_count} workouts")
    print(f"[whoop] Synced {count} cycles, {rec_count} recoveries, {sleep_count} sleeps, {workout_count} workouts")
    return count


# ---------------------------------------------------------------------------
# Garmin Sync (via Official Personal API)
# ---------------------------------------------------------------------------

GARMIN_PERSONAL_BASE = "https://personal.connectapi.garmin.com"


def get_garmin_personal_token() -> str:
    raw_key = os.environ.get("GARMIN_PERSONAL_API_KEY_RAW", "")
    if not raw_key:
        raise RuntimeError("GARMIN_PERSONAL_API_KEY_RAW is not set")
    req = urllib.request.Request(
        f"{GARMIN_PERSONAL_BASE}/personalapitoken-service/personal-api/personal-api-key/token",
        data=b"",
        headers={"Authorization": f"ApiKey {raw_key}", "User-Agent": "health-sync/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8").strip().strip('"')


def sync_garmin(conn: sqlite3.Connection, limit: Optional[int] = 100, days: int = 7) -> int:
    try:
        token = get_garmin_personal_token()
    except Exception as e:
        update_sync_state(conn, "garmin", "auth_error", f"{type(e).__name__}: {e}")
        print(f"[garmin] Auth error: {e}")
        return 0

    headers = {"Authorization": f"Bearer {token}", "User-Agent": "health-sync/1.0"}
    activities: List[Dict[str, Any]] = []
    start = 0
    batch_size = 100 if limit is None else min(limit, 100)
    try:
        while limit is None or len(activities) < limit:
            url = f"{GARMIN_PERSONAL_BASE}/activitylist-service/activities/search/activities?start={start}&limit={batch_size}"
            batch = http_get_json(url, headers)
            if not batch:
                break
            activities.extend(batch)
            if len(batch) < batch_size:
                break
            start += len(batch)
    except urllib.error.HTTPError as e:
        update_sync_state(conn, "garmin", "api_error", f"HTTP {e.code} {e.reason}")
        print(f"[garmin] API error: HTTP {e.code} {e.reason}")
        return 0

    count = 0
    to_process = activities if limit is None else activities[:limit]
    for a in to_process:
        aid = str(a.get("activityId"))
        start_local = a.get("startTimeLocal", "")
        date_str = start_local[:10] if start_local else None
        if not date_str:
            continue
        dist_km = round((a.get("distance") or 0) / 1000.0, 3) if a.get("distance") else None
        dur_min = round((a.get("duration") or 0) / 60.0, 2) if a.get("duration") else None
        moving_min = round((a.get("movingDuration") or 0) / 60.0, 2) if a.get("movingDuration") else None
        pace = None
        if dist_km and dist_km > 0 and dur_min:
            pace = round(dur_min / (dist_km * 0.621371), 2)
        atype = (a.get("activityType") or {}).get("typeKey")

        conn.execute(
            """
            INSERT INTO activities (
                id, source, source_id, date, start_time, activity_type, name,
                distance_km, duration_min, moving_duration_min, avg_pace_min_per_mi,
                avg_hr, max_hr, avg_power_w, avg_cadence_spm,
                elevation_gain_m, elevation_loss_m, calories, raw_json, updated_at
            )
            VALUES (?, 'garmin', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(id) DO UPDATE SET
                distance_km = excluded.distance_km,
                duration_min = excluded.duration_min,
                moving_duration_min = excluded.moving_duration_min,
                avg_pace_min_per_mi = excluded.avg_pace_min_per_mi,
                avg_hr = excluded.avg_hr,
                max_hr = excluded.max_hr,
                avg_power_w = excluded.avg_power_w,
                avg_cadence_spm = excluded.avg_cadence_spm,
                elevation_gain_m = excluded.elevation_gain_m,
                elevation_loss_m = excluded.elevation_loss_m,
                calories = excluded.calories,
                raw_json = excluded.raw_json,
                updated_at = datetime('now')
            """,
            (
                f"garmin:{aid}",
                aid,
                date_str,
                start_local,
                atype,
                a.get("activityName"),
                dist_km,
                dur_min,
                moving_min,
                pace,
                a.get("averageHR"),
                a.get("maxHR"),
                a.get("avgPower"),
                a.get("averageRunningCadenceInStepsPerMinute"),
                a.get("elevationGain"),
                a.get("elevationLoss"),
                a.get("calories"),
                json.dumps(a),
            ),
        )
        count += 1

    # Also sync daily Garmin summaries (steps, RHR, body battery, stress)
    daily_gar_count = 0
    for d_off in range(max(1, min(days, 30))):
        d_str = (datetime.now(timezone.utc) - timedelta(days=d_off)).strftime("%Y-%m-%d")
        try:
            url = f"{GARMIN_PERSONAL_BASE}/usersummary-service/usersummary/daily?calendarDate={d_str}"
            s = http_get_json(url, headers)
            if isinstance(s, dict) and s.get("calendarDate"):
                conn.execute(
                    """
                    INSERT INTO daily_garmin (date, steps, rhr_bpm, body_battery_high, body_battery_low, stress_avg, raw_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
                    ON CONFLICT(date) DO UPDATE SET
                        steps = COALESCE(excluded.steps, daily_garmin.steps),
                        rhr_bpm = COALESCE(excluded.rhr_bpm, daily_garmin.rhr_bpm),
                        body_battery_high = COALESCE(excluded.body_battery_high, daily_garmin.body_battery_high),
                        body_battery_low = COALESCE(excluded.body_battery_low, daily_garmin.body_battery_low),
                        stress_avg = COALESCE(excluded.stress_avg, daily_garmin.stress_avg),
                        raw_json = COALESCE(excluded.raw_json, daily_garmin.raw_json),
                        updated_at = datetime('now')
                    """,
                    (
                        s.get("calendarDate", d_str),
                        s.get("totalSteps"),
                        s.get("restingHeartRate"),
                        s.get("bodyBatteryHighestValue"),
                        s.get("bodyBatteryLowestValue"),
                        s.get("averageStressLevel"),
                        json.dumps(s),
                    ),
                )
                daily_gar_count += 1
        except Exception:
            pass

    conn.commit()
    update_sync_state(conn, "garmin", "ok", f"Synced {count} activities, {daily_gar_count} daily summaries")
    print(f"[garmin] Synced {count} activities, {daily_gar_count} daily summaries")
    return count


# ---------------------------------------------------------------------------
# Whoop OAuth2 Helper
# ---------------------------------------------------------------------------

WHOOP_SCOPES = [
    "offline",
    "read:profile",
    "read:body_measurement",
    "read:cycles",
    "read:recovery",
    "read:sleep",
    "read:workout",
]


def generate_whoop_auth_url(redirect_uri: str = "http://localhost:3000/callback") -> None:
    client_id = os.environ.get("WHOOP_CLIENT_ID")
    if not client_id:
        print("WHOOP_CLIENT_ID is not set.")
        return
    state = secrets.token_urlsafe(12)
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(WHOOP_SCOPES),
        "state": state,
    }
    url = "https://api.prod.whoop.com/oauth/oauth2/auth?" + urllib.parse.urlencode(params)
    print("Open this URL to authorize WHOOP:\n")
    print(url)
    print("\nThen run: python3 sync_health.py --whoop-code '<CODE_OR_REDIRECT_URL>'")


def exchange_whoop_code(code_or_url: str, redirect_uri: str = "http://localhost:3000/callback") -> None:
    client_id = os.environ.get("WHOOP_CLIENT_ID", "")
    client_secret = os.environ.get("WHOOP_CLIENT_SECRET_RAW", "")
    code = code_or_url.strip()
    if code.startswith("http"):
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(code).query)
        code = qs.get("code", [""])[0]

    tokens = http_post_form(
        "https://api.prod.whoop.com/oauth/oauth2/token",
        {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": client_id,
            "client_secret": client_secret,
        },
    )
    os.makedirs(TOKEN_DIR, exist_ok=True)
    path = os.path.join(TOKEN_DIR, "whoop_token.json")
    with open(path, "w") as f:
        json.dump(tokens, f, indent=2)
    print("Saved WHOOP OAuth tokens to", path)


# ---------------------------------------------------------------------------
# Google Health OAuth2 PKCE Helper
# ---------------------------------------------------------------------------

def generate_google_auth_url() -> None:
    client_id = os.environ.get("GOOGLE_HEALTH_CLIENT_ID")
    if not client_id:
        print("GOOGLE_HEALTH_CLIENT_ID is not set.")
        return

    os.makedirs(TOKEN_DIR, exist_ok=True)
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    with open(os.path.join(TOKEN_DIR, "google_pkce.json"), "w") as f:
        json.dump({"code_verifier": verifier}, f)

    params = {
        "client_id": client_id,
        "redirect_uri": "http://127.0.0.1:3000/callback",
        "response_type": "code",
        "scope": " ".join(GOOGLE_SCOPES),
        "access_type": "offline",
        "include_granted_scopes": "true",
        "prompt": "consent",
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(params)
    print("Open this URL to authorize Google Health:\n")
    print(url)
    print("\nThen run: python3 sync_health.py --google-code '<CODE_OR_REDIRECT_URL>'")


def exchange_google_code(code_or_url: str) -> None:
    client_id = os.environ.get("GOOGLE_HEALTH_CLIENT_ID", "")
    client_secret = os.environ.get("GOOGLE_HEALTH_CLIENT_SECRET", "")
    code = code_or_url.strip()
    if code.startswith("http"):
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(code).query)
        code = qs.get("code", [""])[0]

    pkce_file = os.path.join(TOKEN_DIR, "google_pkce.json")
    verifier = ""
    if os.path.exists(pkce_file):
        with open(pkce_file) as f:
            verifier = json.load(f).get("code_verifier", "")

    payload = {
        "client_id": client_id,
        "client_secret": client_secret,
        "code": code,
        "redirect_uri": "http://127.0.0.1:3000/callback",
        "grant_type": "authorization_code",
    }
    if verifier:
        payload["code_verifier"] = verifier

    tokens = http_post_form("https://oauth2.googleapis.com/token", payload)
    os.makedirs(TOKEN_DIR, exist_ok=True)
    with open(os.path.join(TOKEN_DIR, "google_token.json"), "w") as f:
        json.dump(tokens, f, indent=2)
    print("Saved Google Health OAuth tokens to", os.path.join(TOKEN_DIR, "google_token.json"))


def _google_date_str(d: Optional[Dict[str, Any]]) -> Optional[str]:
    if not d:
        return None
    y, m, day = d.get("year"), d.get("month"), d.get("day")
    if y and m and day:
        return f"{int(y):04d}-{int(m):02d}-{int(day):02d}"
    return None


def _get_google_token() -> str:
    token_path = os.path.join(TOKEN_DIR, "google_token.json")
    tokens: Dict[str, Any] = {}
    if os.path.exists(token_path):
        with open(token_path) as f:
            tokens = json.load(f)
    access_token = tokens.get("access_token", "")
    refresh_tok = tokens.get("refresh_token") or os.environ.get("GOOGLE_HEALTH_REFRESH_TOKEN", "")

    if access_token:
        req = urllib.request.Request(
            "https://health.googleapis.com/v4/users/me/profile",
            headers={"Authorization": f"Bearer {access_token}", "User-Agent": "health-sync/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10):
                return access_token
        except urllib.error.HTTPError as e:
            if e.code != 401 or not refresh_tok:
                raise
    elif not refresh_tok:
        raise RuntimeError("google_token.json or GOOGLE_HEALTH_REFRESH_TOKEN not found")

    refreshed = http_post_form(
        "https://oauth2.googleapis.com/token",
        {
            "client_id": os.environ.get("GOOGLE_HEALTH_CLIENT_ID", ""),
            "client_secret": os.environ.get("GOOGLE_HEALTH_CLIENT_SECRET", ""),
            "refresh_token": refresh_tok,
            "grant_type": "refresh_token",
        },
    )
    tokens["access_token"] = refreshed["access_token"]
    os.makedirs(TOKEN_DIR, exist_ok=True)
    with open(token_path, "w") as f:
        json.dump(tokens, f, indent=2)
    return tokens["access_token"]


def sync_google_health(conn: sqlite3.Connection, days: int = 30, all_history: bool = False) -> int:
    try:
        token = _get_google_token()
    except Exception as e:
        update_sync_state(conn, "google_health", "auth_error", str(e))
        print(f"[google_health] Auth error: {e}")
        return 0

    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "health-sync/1.0",
        "Content-Type": "application/json",
    }
    daily: Dict[str, Dict[str, Any]] = {}

    def ensure_day(ds: str) -> Dict[str, Any]:
        return daily.setdefault(ds, {})

    # 1. Steps via dailyRollUp (in 90-day chunks)
    end_dt = datetime.now(timezone.utc).date() + timedelta(days=1)
    earliest_dt = datetime(2024, 1, 1).date() if all_history else (end_dt - timedelta(days=days))
    cur_end = end_dt
    while cur_end > earliest_dt:
        cur_start = max(earliest_dt, cur_end - timedelta(days=90))
        rollup_body = json.dumps({
            "range": {
                "start": {"date": {"year": cur_start.year, "month": cur_start.month, "day": cur_start.day}},
                "end": {"date": {"year": cur_end.year, "month": cur_end.month, "day": cur_end.day}},
            },
            "windowSizeDays": 1,
        }).encode("utf-8")
        try:
            req = urllib.request.Request(
                "https://health.googleapis.com/v4/users/me/dataTypes/steps/dataPoints:dailyRollUp",
                data=rollup_body,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                pts = json.loads(r.read().decode("utf-8")).get("rollupDataPoints", [])
                for dp in pts:
                    ds = _google_date_str((dp.get("civilStartTime") or {}).get("date"))
                    cnt = (dp.get("steps") or {}).get("countSum")
                    if ds and cnt is not None:
                        ensure_day(ds)["steps"] = int(cnt)
        except urllib.error.HTTPError as e:
            print(f"[google_health] Steps rollup error ({cur_start}..{cur_end}): HTTP {e.code}")
        cur_end = cur_start

    # 2. Daily RHR, HRV, Respiratory Rate, VO2 Max (with pagination)
    def fetch_points(dt: str, page_size: int = 100) -> List[Dict[str, Any]]:
        points: List[Dict[str, Any]] = []
        page_token: Optional[str] = None
        max_pages = 50 if all_history else 1
        for _ in range(max_pages):
            url = f"https://health.googleapis.com/v4/users/me/dataTypes/{dt}/dataPoints?pageSize={page_size}"
            if page_token:
                url += f"&pageToken={urllib.parse.quote(page_token)}"
            resp = http_get_json(url, headers)
            batch = resp.get("dataPoints", [])
            points.extend(batch)
            page_token = resp.get("nextPageToken")
            if not page_token or not batch:
                break
        return points

    for dp in fetch_points("daily-resting-heart-rate"):
        obj = dp.get("dailyRestingHeartRate") or {}
        ds = _google_date_str(obj.get("date"))
        bpm = obj.get("beatsPerMinute")
        if ds and bpm is not None:
            is_fitbit = (dp.get("dataSource") or {}).get("platform") == "FITBIT"
            if is_fitbit or "pixel_rhr" not in ensure_day(ds):
                ensure_day(ds)["pixel_rhr"] = float(bpm)

    for dp in fetch_points("daily-heart-rate-variability"):
        obj = dp.get("dailyHeartRateVariability") or {}
        ds = _google_date_str(obj.get("date"))
        hrv = obj.get("averageHeartRateVariabilityMilliseconds")
        if ds and hrv is not None:
            ensure_day(ds)["pixel_hrv_ms"] = float(hrv)

    for dp in fetch_points("daily-respiratory-rate"):
        obj = dp.get("dailyRespiratoryRate") or {}
        ds = _google_date_str(obj.get("date"))
        rr = obj.get("breathsPerMinute")
        if ds and rr is not None:
            is_fitbit = (dp.get("dataSource") or {}).get("platform") == "FITBIT"
            if is_fitbit or "pixel_resp_rate" not in ensure_day(ds):
                ensure_day(ds)["pixel_resp_rate"] = float(rr)

    for dp in fetch_points("vo2-max"):
        obj = dp.get("vo2Max") or {}
        ds = _google_date_str(((obj.get("sampleTime") or {}).get("civilTime") or {}).get("date"))
        v = obj.get("vo2Max")
        if ds and v is not None:
            ensure_day(ds)["vo2_max"] = round(float(v), 2)

    count = 0
    for ds, vals in sorted(daily.items()):
        conn.execute(
            """
            INSERT INTO daily_google (date, steps, pixel_rhr, pixel_hrv_ms, pixel_resp_rate, vo2_max, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(date) DO UPDATE SET
                steps = COALESCE(excluded.steps, daily_google.steps),
                pixel_rhr = COALESCE(excluded.pixel_rhr, daily_google.pixel_rhr),
                pixel_hrv_ms = COALESCE(excluded.pixel_hrv_ms, daily_google.pixel_hrv_ms),
                pixel_resp_rate = COALESCE(excluded.pixel_resp_rate, daily_google.pixel_resp_rate),
                vo2_max = COALESCE(excluded.vo2_max, daily_google.vo2_max),
                updated_at = datetime('now')
            """,
            (
                ds,
                vals.get("steps"),
                vals.get("pixel_rhr"),
                vals.get("pixel_hrv_ms"),
                vals.get("pixel_resp_rate"),
                vals.get("vo2_max"),
            ),
        )
        count += 1

    # 3. Blood Glucose (Dexcom Stelo / Health Connect)
    bg_count = 0
    try:
        local_tz = get_local_tz()
        bg_pts = fetch_points("blood-glucose", page_size=1000)
        bg_rows = []
        now_iso = datetime.now(timezone.utc).isoformat()
        for p in bg_pts:
            bg = p.get("bloodGlucose") or {}
            mgdl = bg.get("bloodGlucoseMilligramsPerDeciliter")
            phys = (bg.get("sampleTime") or {}).get("physicalTime")
            if phys and mgdl is not None:
                ds_info = p.get("dataSource") or {}
                app = (ds_info.get("application") or {}).get("packageName", "")
                dev = (ds_info.get("device") or {}).get("manufacturer", "")
                plat = ds_info.get("platform", "")
                pid = p.get("name", "").split("/")[-1] or phys
                dt_local = datetime.fromisoformat(phys.replace("Z", "+00:00")).astimezone(local_tz)
                bg_rows.append((
                    f"bg_{pid}",
                    "blood-glucose",
                    dt_local.strftime("%Y-%m-%d"),
                    plat,
                    f"{dev} ({app})".strip(),
                    float(mgdl),
                    json.dumps(p),
                    now_iso,
                ))
        if bg_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO google_data_points
                (id, data_type, date, platform, device, value_num, raw_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                bg_rows,
            )
            bg_count = len(bg_rows)
    except Exception as e:
        print(f"[google_health] blood-glucose sync warning: {e}")

    # 4. Pixel Sleep Skin Temperature (daily-sleep-temperature-derivations)
    temp_count = 0
    try:
        for p in fetch_points("daily-sleep-temperature-derivations", page_size=100):
            td = p.get("dailySleepTemperatureDerivations") or {}
            ds = _google_date_str(td.get("date"))
            nt = td.get("nightlyTemperatureCelsius")
            bt = td.get("baselineTemperatureCelsius")
            dev = (float(nt) - float(bt)) if (nt is not None and bt is not None) else None
            if ds and nt is not None:
                conn.execute(
                    """
                    INSERT INTO daily_google (date, pixel_skin_temp_c, pixel_temp_dev_c, updated_at)
                    VALUES (?, ?, ?, datetime('now'))
                    ON CONFLICT(date) DO UPDATE SET
                        pixel_skin_temp_c = COALESCE(excluded.pixel_skin_temp_c, daily_google.pixel_skin_temp_c),
                        pixel_temp_dev_c = COALESCE(excluded.pixel_temp_dev_c, daily_google.pixel_temp_dev_c),
                        updated_at = datetime('now')
                    """,
                    (ds, float(nt), dev),
                )
                temp_count += 1
    except Exception as e:
        print(f"[google_health] temp sync warning: {e}")

    # 5. Google Health Nutrition Logs (nutrition-log -> nutrition_logs)
    nut_count = 0
    try:
        for p in fetch_points("nutrition-log", page_size=100):
            dp_id = p.get("name", "").split("/")[-1]
            nl = p.get("nutritionLog") or {}
            iv = nl.get("interval") or {}
            cst = iv.get("civilStartTime") or {}
            d_obj = cst.get("date") or {}
            t_obj = cst.get("time") or {}
            ds = _google_date_str(d_obj)
            if not ds:
                continue
            hh = int(t_obj.get("hours", 0))
            mm = int(t_obj.get("minutes", 0))
            logged_at = f"{ds}T{hh:02d}:{mm:02d}:00"
            is_after_8 = 1 if hh >= 20 else 0
            meal_type = (nl.get("mealType") or "meal").lower()
            food_name = nl.get("foodDisplayName") or "Food entry"
            meal_name = f"[{meal_type}] {food_name}"
            kcal = float((nl.get("energy") or {}).get("kcal") or 0.0)
            carbs = float((nl.get("totalCarbohydrate") or {}).get("grams") or 0.0)
            fat = float((nl.get("totalFat") or {}).get("grams") or 0.0)
            prot = fiber = sugar = sodium_mg = 0.0
            for n in nl.get("nutrients") or []:
                k = n.get("nutrient")
                q = n.get("quantity") or {}
                g_val = float(q["grams"]) if q.get("grams") is not None else (float(q["milligrams"]) / 1000.0 if q.get("milligrams") is not None else 0.0)
                if k == "PROTEIN":
                    prot += g_val
                elif k == "DIETARY_FIBER":
                    fiber += g_val
                elif k == "SUGAR":
                    sugar += g_val
                elif k == "SODIUM":
                    sodium_mg += g_val * 1000.0
            conn.execute(
                """
                INSERT INTO nutrition_logs
                    (id, source, date, logged_at, meal_name, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g, sodium_mg, is_after_8pm, raw_json, updated_at)
                VALUES (?, 'google_health', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(id) DO UPDATE SET
                    date=excluded.date, logged_at=excluded.logged_at, meal_name=excluded.meal_name,
                    calories=excluded.calories, protein_g=excluded.protein_g, carbs_g=excluded.carbs_g,
                    fat_g=excluded.fat_g, fiber_g=excluded.fiber_g, sugar_g=excluded.sugar_g,
                    sodium_mg=excluded.sodium_mg, is_after_8pm=excluded.is_after_8pm,
                    raw_json=excluded.raw_json, updated_at=datetime('now')
                """,
                (f"google_health:{dp_id}", ds, logged_at, meal_name, kcal, prot, carbs, fat, fiber, sugar, sodium_mg, is_after_8, json.dumps(p)),
            )
            nut_count += 1
    except Exception as e:
        print(f"[google_health] nutrition sync warning: {e}")

    # 6. SpO2, Active Zone Minutes, Weight, Body Fat -> google_data_points
    dp_count = 0
    now_iso2 = datetime.now(timezone.utc).isoformat()
    dp_specs = [
        ("oxygen-saturation", "oxygenSaturation", "percentage", "sampleTime"),
        ("active-zone-minutes", "activeZoneMinutes", "activeZoneMinutes", "interval"),
        ("weight", "weight", "weight", "sampleTime"),
        ("body-fat", "bodyFat", "percentage", "sampleTime"),
    ]
    for dt_name, key_name, val_field, time_key in dp_specs:
        try:
            for p in fetch_points(dt_name, page_size=200):
                obj = p.get(key_name) or {}
                t_block = obj.get(time_key) or {}
                phys = t_block.get("physicalTime") or t_block.get("startTime")
                ds = (phys[:10] if phys else _google_date_str((t_block.get("civilTime") or {}).get("date")))
                raw_v = obj.get(val_field)
                if isinstance(raw_v, dict):
                    raw_v = raw_v.get("grams") / 453.59237 if raw_v.get("grams") is not None else raw_v.get("kilograms")
                if ds and raw_v is not None:
                    pid = p.get("name", "").split("/")[-1] or f"{dt_name}_{ds}_{dp_count}"
                    ds_info = p.get("dataSource") or {}
                    plat = ds_info.get("platform", "")
                    dev = (ds_info.get("device") or {}).get("displayName", "")
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO google_data_points
                        (id, data_type, date, platform, device, value_num, raw_json, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (f"{dt_name}_{pid}", dt_name, ds, plat, dev, float(raw_v), json.dumps(p), now_iso2),
                    )
                    dp_count += 1
        except Exception as e:
            print(f"[google_health] {dt_name} sync warning: {e}")

    # 7. Cache 2-second Pixel Watch Heart Rate -> pixel_hr_2s
    hr2s_count = 0
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS pixel_hr_2s (
                ts_utc TEXT PRIMARY KEY,
                date_est TEXT NOT NULL,
                ts_est TEXT NOT NULL,
                bpm REAL NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pixel_hr_2s_date ON pixel_hr_2s(date_est, ts_est)")
        local_tz = get_local_tz()
        hr_cutoff = (datetime.now(local_tz) - timedelta(days=(60 if all_history else max(1, days)))).strftime("%Y-%m-%d")
        hr_rows = []
        hr_pt = None
        max_pages = 35 if all_history else min(35, max(5, days * 3))
        for _ in range(max_pages):
            hr_url = "https://health.googleapis.com/v4/users/me/dataTypes/heart-rate/dataPoints?pageSize=10000"
            if hr_pt:
                hr_url += f"&pageToken={urllib.parse.quote(hr_pt)}"
            hr_resp = http_get_json(hr_url, headers)
            hr_dps = hr_resp.get("dataPoints", [])
            if not hr_dps:
                break
            oldest_hr_ds = None
            for dp in hr_dps:
                hr_obj = dp.get("heartRate") or {}
                phys = (hr_obj.get("sampleTime") or {}).get("physicalTime")
                bpm = hr_obj.get("beatsPerMinute")
                if phys and bpm is not None:
                    dt_local = datetime.fromisoformat(phys.replace("Z", "+00:00")).astimezone(local_tz)
                    ds_local = dt_local.strftime("%Y-%m-%d")
                    oldest_hr_ds = ds_local
                    if ds_local >= hr_cutoff:
                        hr_rows.append((phys, ds_local, dt_local.replace(tzinfo=None).isoformat(), float(bpm)))
            hr_pt = hr_resp.get("nextPageToken")
            if not hr_pt or (oldest_hr_ds is not None and oldest_hr_ds < hr_cutoff):
                break
        if hr_rows:
            conn.executemany(
                "INSERT OR REPLACE INTO pixel_hr_2s (ts_utc, date_est, ts_est, bpm) VALUES (?, ?, ?, ?)",
                hr_rows,
            )
            hr2s_count = len(hr_rows)
    except Exception as e:
        print(f"[google_health] 2s HR cache warning: {e}")

    conn.commit()
    update_sync_state(conn, "google_health", "ok", f"Synced {count} days, {bg_count} glucose, {temp_count} temp, {nut_count} nutrition, {dp_count} pts, {hr2s_count} hr2s")
    print(f"[google_health] Synced {count} days, {bg_count} glucose, {temp_count} temp, {nut_count} nutrition, {dp_count} pts, {hr2s_count} hr2s")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Garmin, Whoop, and Google Health into health.db")
    parser.add_argument("--db", default=DB_PATH, help="Path to SQLite health.db")
    parser.add_argument("--days", type=int, default=30, help="Days of history to sync")
    parser.add_argument("--all", action="store_true", help="Pull all available history across all sources")
    parser.add_argument("--whoop-auth-url", action="store_true", help="Print WHOOP OAuth URL")
    parser.add_argument("--whoop-code", help="Exchange WHOOP OAuth code or callback URL")
    parser.add_argument("--google-auth-url", action="store_true", help="Print Google Health OAuth URL")
    parser.add_argument("--google-code", help="Exchange Google Health OAuth code or callback URL")
    args = parser.parse_args()

    if args.whoop_auth_url:
        generate_whoop_auth_url()
        return
    if args.whoop_code:
        exchange_whoop_code(args.whoop_code)
        return
    if args.google_auth_url:
        generate_google_auth_url()
        return
    if args.google_code:
        exchange_google_code(args.google_code)
        return

    conn = sqlite3.connect(args.db)
    try:
        sync_whoop(conn, days=args.days, all_history=args.all)
        sync_garmin(conn, limit=None if args.all else 100, days=args.days)
        sync_google_health(conn, days=args.days, all_history=args.all)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
