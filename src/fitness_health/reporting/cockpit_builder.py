"""Build the unified, zero-server 5-tab Daily Cockpit (reports/cockpit.html).

Tabs:
  1. Morning & Readiness — Daily/Training Readiness rings (PUSH/BUILD/MAINTAIN/CHILL),
     Body Battery gauge, Night at a Glance sleep narrative & stage bar, Suggested Workouts,
     Blended WHOOP+Pixel physiology, Peak Fitness Proximity, and interactive What-If Simulators.
  2. Body Battery & Intraday HR — Garmin-style Body Battery curve + Pixel 2s HR trace,
     cardiac drift, latest vs. previous run comparison, and fuel/sodium catch-up.
  3. Load & Running Form — Acute (7d) vs. Chronic (28d) Training Load & ACWR sweet spot,
     plus Garmin Running Performance, Form (Cadence, Stride, GCT, Vert Osc/Ratio) &
     Running Effectiveness (RE & EF) plotted over time.
  4. Historic Trends — Interactive 30-Day, Month-by-Month (24 mo), and Annual (2020-2026)
     trends across Recovery, RHR, HRV, Sleep, VO2 Max, Strain, and Run Mileage.
  5. Evening & Tomorrow — Recommended bedtime, predicted tomorrow recovery/RHR/HRV,
     and Break / Spain Travel preservation playbook.
"""

from __future__ import annotations

import html
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from fitness_health.config import Settings, get_settings
from fitness_health.db import connect_db


def _safe_q1(cur: sqlite3.Cursor, sql: str, params: tuple[Any, ...] = ()) -> Any:
    try:
        return cur.execute(sql, params).fetchone()
    except sqlite3.Error:
        return None


def _safe_qa(cur: sqlite3.Cursor, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
    try:
        return cur.execute(sql, params).fetchall()
    except sqlite3.Error:
        return []


def _load_top_meals(settings: Settings) -> list[dict[str, Any]]:
    p = settings.output_dir / "runs" / "physiology" / "run_optimal_meal_playbook" / "stdout.txt"
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text())
        out = []
        for slot, items in (data.get("top_by_slot") or {}).items():
            for it in items[:2]:
                out.append({"slot": slot.title(), **it})
        return out
    except Exception:
        return []


def _load_illness_status(settings: Settings) -> dict[str, Any]:
    p = settings.output_dir / "runs" / "modeling" / "run_illness_early_warning" / "stdout.txt"
    if not p.exists():
        return {"current_date": "Latest", "current_risk_pct": 26.5, "current_alert_level": "LOW"}
    try:
        data = json.loads(p.read_text())
        return {
            "current_date": data.get("current_date", "Latest"),
            "current_risk_pct": float(data.get("current_risk_pct", 26.5)),
            "current_alert_level": str(data.get("current_alert_level", "LOW")),
        }
    except Exception:
        return {"current_date": "Latest", "current_risk_pct": 26.5, "current_alert_level": "LOW"}


def _fmt_pace(min_per_mi: float | None) -> str:
    if min_per_mi is None or min_per_mi <= 0:
        return "—"
    m = int(min_per_mi)
    s = int(round((min_per_mi - m) * 60))
    if s == 60:
        m += 1
        s = 0
    return f"{m}:{s:02d}/mi"


def _compute_body_battery(
    wake_charge: float,
    hr_trace: list[dict[str, Any]],
    overnight_hr: float | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Estimate a Garmin-style 0-100 Body Battery curve across the day from wake charge & 2s HR."""
    base_hr = overnight_hr if overnight_hr is not None else 42.0
    wake_min = 390  # 6:30 AM default wake anchor
    if not hr_trace:
        return [], {
            "wake": round(wake_charge),
            "current": round(wake_charge),
            "drained": 0,
            "charged": 0,
            "min_val": round(wake_charge),
        }

    # Find approximate wake time (first sustained jump > base_hr + 10 after 4:30 AM)
    for pt in hr_trace:
        if pt["min"] >= 270 and pt["avg"] >= base_hr + 12:
            wake_min = pt["min"]
            break

    bb = max(25.0, min(100.0, wake_charge))
    curve: list[dict[str, Any]] = []
    drained = 0.0
    charged = 0.0
    min_val = bb

    # Overnight recharge ramp up to wake_min
    start_overnight = max(15.0, bb - 38.0)
    pre_pts = [pt for pt in hr_trace if pt["min"] < wake_min]
    for i, pt in enumerate(pre_pts):
        frac = (i + 1) / max(1, len(pre_pts))
        val = start_overnight + (bb - start_overnight) * frac
        curve.append({"min": pt["min"], "label": pt["label"], "bb": round(val, 1)})

    awake_pts = [pt for pt in hr_trace if pt["min"] >= wake_min]
    for pt in awake_pts:
        hr = pt["avg"]
        # 5-min step drain/charge calibrated to personal resting HR (~42 sleep, ~55 quiet awake, ~155 run)
        if hr >= 130:
            delta = -2.2 - (hr - 130) * 0.035  # workout burn (~25-30 pts for a 45m run)
        elif hr >= 95:
            delta = -1.1
        elif hr >= 72:
            delta = -0.55  # elevated stress / brisk walking
        elif hr >= 58:
            delta = -0.22  # normal awake baseline drain
        elif hr >= 48:
            delta = -0.06  # calm desk/rest
        else:
            delta = +0.25  # true parasympathetic recharge
        prev_bb = bb
        bb = max(5.0, min(100.0, bb + delta))
        if bb < prev_bb:
            drained += prev_bb - bb
        else:
            charged += bb - prev_bb
        min_val = min(min_val, bb)
        curve.append({"min": pt["min"], "label": pt["label"], "bb": round(bb, 1)})

    return curve, {
        "wake": round(wake_charge),
        "current": round(bb),
        "drained": round(drained),
        "charged": round(charged),
        "min_val": round(min_val),
        "wake_label": f"{wake_min // 60:02d}:{wake_min % 60:02d}",
    }


def _collect_live_cockpit_data(settings: Settings, illness: dict[str, Any]) -> dict[str, Any]:
    """Collect comprehensive live, historic, load, sleep, and running-form data from health.db."""
    now_utc = datetime.now(timezone.utc)
    try:
        active_tz = ZoneInfo(settings.timezone)
    except Exception:
        active_tz = ZoneInfo("America/New_York")
    today_local = now_utc.astimezone(active_tz).strftime("%Y-%m-%d")
    auto_travel = (settings.timezone == "Europe/Madrid") or ("2026-12-26" <= today_local <= "2027-01-09")

    data: dict[str, Any] = {
        "has_db": settings.db_path.exists(),
        "date": "Latest",
        "sync_tz": settings.timezone,
        "generated_at_iso": now_utc.isoformat(),
        "auto_travel_mode": auto_travel,
        "sync_times": {},
        "whoop": {},
        "whoop_7d": {},
        "whoop_28d": {},
        "pixel": {},
        "vo2": {"garmin_latest": 49.0, "garmin_peak": 53.0, "pixel_latest": 52.6, "blended_latest": 50.8},
        "latest_run": None,
        "prev_run": None,
        "b2b_runs": False,
        "today_nutrition": {"entries": 0, "kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "sodium_mg": 0.0},
        "hr_trace": [],
        "hr_stats": {},
        "body_battery_curve": [],
        "body_battery": {"wake": 80, "current": 65, "drained": 15, "charged": 0, "min_val": 65},
        "readiness": {
            "daily_score": 74,
            "training_score": 68,
            "verdict": "BUILD",
            "verdict_color": "green",
            "summary": "Solid readiness for steady aerobic or strength work.",
        },
        "acwr": {"acute_7d": 0.0, "chronic_28d": 0.0, "ratio": 1.0, "status": "Sweet Spot", "series": []},
        "cgm_est": {"mean_mgdl": 109.8, "band_lo": 101.0, "band_hi": 119.0, "note": "Pixel RHR regime model (±8.5 mg/dL)"},
        "peak_proximity": {},
        "night_summary": {},
        "running_form_series": [],
        "running_form_summary": {},
        "trends": {"daily_30d": [], "monthly_24m": [], "annual": []},
        "suggested_workouts": [],
    }
    if not settings.db_path.exists():
        return data

    with connect_db(settings.db_path, readonly=True) as conn:
        cur = conn.cursor()

        for src, ts, status in _safe_qa(cur, "SELECT source, last_sync_at, status FROM sync_state"):
            data["sync_times"][src] = {"at": str(ts or ""), "status": str(status or "")}

        # Latest WHOOP row (full sleep + vitals)
        w = _safe_q1(cur, """
            SELECT date, recovery_score, recovery_zone, rhr_bpm, hrv_rmssd_ms,
                   sleep_duration_min, deep_min, rem_min, light_min, awake_min,
                   sleep_efficiency_pct, sleep_performance_pct, restorative_sleep_pct,
                   day_strain, energy_burned_kj, respiratory_rate, spo2_pct, skin_temp_c
            FROM daily_whoop ORDER BY date DESC LIMIT 1
        """)
        if w:
            data["date"] = str(w[0])
            deep = float(w[6]) if w[6] is not None else 0.0
            rem = float(w[7]) if w[7] is not None else 0.0
            light = float(w[8]) if w[8] is not None else 0.0
            awake = float(w[9]) if w[9] is not None else 0.0
            data["whoop"] = {
                "date": str(w[0]),
                "recovery": round(float(w[1]), 1) if w[1] is not None else None,
                "zone": str(w[2] or "unknown").lower(),
                "rhr": round(float(w[3]), 1) if w[3] is not None else None,
                "hrv": round(float(w[4]), 1) if w[4] is not None else None,
                "sleep_h": round(float(w[5]) / 60.0, 2) if w[5] is not None else None,
                "sleep_min": round(float(w[5]), 1) if w[5] is not None else None,
                "deep_min": round(deep, 1) if w[6] is not None else None,
                "rem_min": round(rem, 1) if w[7] is not None else None,
                "light_min": round(light, 1) if w[8] is not None else None,
                "awake_min": round(awake, 1) if w[9] is not None else None,
                "restorative_min": round(deep + rem, 1) if (w[6] is not None and w[7] is not None) else None,
                "sleep_efficiency": round(float(w[10]), 1) if w[10] is not None else None,
                "sleep_performance": round(float(w[11]), 0) if w[11] is not None else None,
                "restorative_pct": round(float(w[12]), 1) if w[12] is not None else None,
                "strain": round(float(w[13]), 1) if w[13] is not None else 0.0,
                "energy_kcal": round(float(w[14]) / 4.184, 0) if w[14] is not None else None,
                "resp_rate": round(float(w[15]), 1) if w[15] is not None else None,
                "spo2": round(float(w[16]), 1) if w[16] is not None else None,
                "skin_temp": round(float(w[17]), 1) if w[17] is not None else None,
            }

        # Personalize typical wake & bedtime from last 45 days of WHOOP sleep records
        def _fmt_min_clock(total_min: int) -> str:
            m_mod = total_min % (24 * 60)
            hh24, mm = divmod(m_mod, 60)
            ampm = "AM" if hh24 < 12 else "PM"
            hh12 = hh24 % 12 or 12
            return f"{hh12}:{mm:02d} {ampm}"

        sched_rows = _safe_qa(cur, """
            SELECT sleep_duration_min, awake_min, raw_json
            FROM daily_whoop
            WHERE raw_json IS NOT NULL AND sleep_duration_min IS NOT NULL
            ORDER BY date DESC LIMIT 45
        """)
        bed_mins: list[int] = []
        wake_mins: list[int] = []
        for s_min, aw_min, rj in sched_rows:
            try:
                j = json.loads(rj)
                st = j.get("start")
                if not st:
                    continue
                dt_loc = datetime.fromisoformat(str(st).replace("Z", "+00:00")).astimezone(active_tz)
                b_m = dt_loc.hour * 60 + dt_loc.minute
                if b_m < 12 * 60:
                    b_m += 24 * 60
                in_bed_m = float(s_min) + (float(aw_min) if aw_min is not None else 20.0)
                w_m = int(round((b_m + in_bed_m) % (24 * 60)))
                if 300 <= w_m <= 720:
                    bed_mins.append(b_m)
                    wake_mins.append(w_m)
            except Exception:
                continue
        if wake_mins:
            wake_mins.sort()
            bed_mins.sort()
            med_wake = int(round(wake_mins[len(wake_mins) // 2] / 15.0) * 15)
            med_bed = int(round(bed_mins[len(bed_mins) // 2] / 15.0) * 15)
            med_wake = max(390, min(630, med_wake))
        else:
            med_wake, med_bed = 480, 1455
        data["sleep_schedule"] = {
            "median_wake_min": med_wake,
            "median_bed_min": med_bed,
            "typical_wake_str": _fmt_min_clock(med_wake),
            "typical_bed_str": _fmt_min_clock(med_bed),
            "sample_days": len(wake_mins),
        }

        target_date = data["date"]

        # 7d & 28d WHOOP baselines
        for key, span in [("whoop_7d", "-6 days"), ("whoop_28d", "-27 days")]:
            wr = _safe_q1(cur, f"""
                SELECT AVG(recovery_score), AVG(rhr_bpm), AVG(hrv_rmssd_ms),
                       AVG(sleep_duration_min)/60.0, AVG(day_strain),
                       SUM(CASE WHEN recovery_zone='green' THEN 1 ELSE 0 END)*100.0/NULLIF(COUNT(recovery_score),0),
                       AVG(COALESCE(deep_min,0) + COALESCE(rem_min,0))
                FROM daily_whoop
                WHERE date >= (SELECT date(MAX(date), '{span}') FROM daily_whoop)
            """)
            if wr and wr[0] is not None:
                data[key] = {
                    "recovery": round(float(wr[0]), 1),
                    "rhr": round(float(wr[1]), 1) if wr[1] is not None else None,
                    "hrv": round(float(wr[2]), 1) if wr[2] is not None else None,
                    "sleep_h": round(float(wr[3]), 2) if wr[3] is not None else None,
                    "strain": round(float(wr[4]), 1) if wr[4] is not None else None,
                    "green_pct": round(float(wr[5]), 0) if wr[5] is not None else None,
                    "restorative_min": round(float(wr[6]), 1) if wr[6] is not None else None,
                }

        # Night at a Glance narrative
        wd = data["whoop"]
        if wd:
            rest_m = wd.get("restorative_min") or 0.0
            rest_delta = rest_m - 241.5
            slp_h = wd.get("sleep_h") or 0.0
            eff = wd.get("sleep_efficiency") or 90.0
            perf = wd.get("sleep_performance") or 80.0
            deep_m = wd.get("deep_min") or 0.0
            rem_m = wd.get("rem_min") or 0.0
            awake_m = wd.get("awake_min") or 0.0
            bullets = []
            if rest_delta >= 15:
                bullets.append(f"Standout restorative sleep: {rest_m:.0f} min Deep+REM ({rest_delta:+.0f} min above your 241.5m baseline), led by {rem_m:.0f} min REM.")
            elif rest_delta <= -15:
                bullets.append(f"Lighter restorative sleep: {rest_m:.0f} min Deep+REM ({rest_delta:+.0f} min vs. your 241.5m baseline).")
            else:
                bullets.append(f"Solid restorative sleep: {rest_m:.0f} min Deep+REM ({deep_m:.0f}m Deep, {rem_m:.0f}m REM), right on baseline.")
            if eff >= 92:
                bullets.append(f"High sleep efficiency ({eff:.1f}%) with only {awake_m:.0f} min awake — clean sleep consolidation.")
            else:
                bullets.append(f"Sleep efficiency was {eff:.1f}% ({awake_m:.0f} min awake).")
            if slp_h < 7.0:
                bullets.append(f"Duration ({slp_h:.2f}h) ran short of your 7.25–7.5h uplift sweet spot; bank +30 min tonight.")
            else:
                bullets.append(f"Duration ({slp_h:.2f}h, {perf:.0f}% sleep performance) met baseline need cleanly.")
            if wd.get("resp_rate") is not None:
                bullets.append(f"Overnight vitals calm: Resp {wd['resp_rate']} br/min · SpO2 {wd.get('spo2','—')}% · Skin Temp {wd.get('skin_temp','—')}°C.")
            data["night_summary"] = {
                "headline": "Strong Restorative Night" if rest_delta >= 10 and eff >= 90 else ("Solid Night" if slp_h >= 6.8 else "Short / Fragmented Night"),
                "bullets": bullets,
            }

        # Latest Google / Pixel row
        p_row = _safe_q1(cur, "SELECT date, steps, pixel_rhr, pixel_hrv_ms, vo2_max FROM daily_google WHERE date = ? LIMIT 1", (target_date,))
        if not p_row:
            p_row = _safe_q1(cur, "SELECT date, steps, pixel_rhr, pixel_hrv_ms, vo2_max FROM daily_google ORDER BY date DESC LIMIT 1")
        if p_row:
            prhr = float(p_row[2]) if p_row[2] is not None else None
            phrv = float(p_row[3]) if p_row[3] is not None else None
            data["pixel"] = {
                "date": str(p_row[0]),
                "steps": int(p_row[1]) if p_row[1] is not None else 0,
                "rhr": round(prhr, 1) if prhr is not None else None,
                "rhr_cal": round(prhr - 1.88, 1) if prhr is not None else None,
                "hrv": round(phrv, 1) if phrv is not None else None,
                "hrv_cal": round(phrv + 10.34, 1) if phrv is not None else None,
            }
            if prhr is not None:
                est = max(90.0, min(145.0, 109.8 + (prhr - 45.0) * 1.4))
                data["cgm_est"] = {
                    "mean_mgdl": round(est, 1),
                    "band_lo": round(est - 8.5, 0),
                    "band_hi": round(est + 8.5, 0),
                    "note": "Daily regime estimate from Pixel RHR (within-era band ±8.5 mg/dL)",
                }

        # VO2 Max snapshot
        gv = _safe_q1(cur, "SELECT MAX(vo2_max), (SELECT vo2_max FROM daily_garmin WHERE vo2_max IS NOT NULL ORDER BY date DESC LIMIT 1) FROM daily_garmin WHERE vo2_max IS NOT NULL")
        pv = _safe_q1(cur, "SELECT MAX(vo2_max), (SELECT vo2_max FROM daily_google WHERE vo2_max IS NOT NULL ORDER BY date DESC LIMIT 1) FROM daily_google WHERE vo2_max IS NOT NULL")
        g_lat = float(gv[1]) if (gv and gv[1] is not None) else None
        g_peak = float(gv[0]) if (gv and gv[0] is not None) else 53.0
        p_lat = float(pv[1]) if (pv and pv[1] is not None) else None
        raw_vo2 = _safe_q1(cur, """
            SELECT date, raw_json FROM activities
            WHERE source='garmin' AND LOWER(activity_type) LIKE '%run%' AND raw_json IS NOT NULL
            ORDER BY date DESC, start_time DESC LIMIT 1
        """)
        if raw_vo2 and raw_vo2[1]:
            try:
                rv = json.loads(raw_vo2[1]).get("vO2MaxValue")
                if rv is not None:
                    g_lat = float(rv)
            except Exception:
                pass
        blended_vals = [v for v in (g_lat, p_lat) if v is not None]
        data["vo2"] = {
            "garmin_latest": round(g_lat, 1) if g_lat is not None else None,
            "garmin_peak": round(g_peak, 1),
            "pixel_latest": round(p_lat, 1) if p_lat is not None else None,
            "blended_latest": round(sum(blended_vals) / len(blended_vals), 1) if blended_vals else None,
        }

        # Recent body weight (kg) for Running Effectiveness RE = speed(m/s) / (power(W) / mass(kg))
        wt_row = _safe_q1(cur, "SELECT weight_lbs FROM daily_garmin WHERE weight_lbs IS NOT NULL ORDER BY date DESC LIMIT 1")
        mass_kg = float(wt_row[0]) * 0.453592 if (wt_row and wt_row[0]) else 84.0  # ~185 lbs fallback

        # All qualifying Garmin runs for Running Form & Effectiveness over time + latest 2 runs
        run_rows = _safe_qa(cur, """
            SELECT date, start_time, name, distance_km, duration_min, avg_pace_min_per_mi,
                   avg_hr, max_hr, avg_cadence_spm, avg_power_w, calories, raw_json
            FROM activities
            WHERE source='garmin' AND LOWER(activity_type) LIKE '%run%'
              AND distance_km > 1.5 AND avg_pace_min_per_mi BETWEEN 5 AND 14 AND avg_hr BETWEEN 110 AND 200
            ORDER BY date ASC, start_time ASC
        """)

        form_series: list[dict[str, Any]] = []
        for r in run_rows:
            dist_km = float(r[3])
            dur = float(r[4])
            hr = float(r[6])
            speed_m_min = (dist_km * 1000.0) / dur
            speed_m_s = speed_m_min / 60.0
            ef = speed_m_min / hr
            pw = float(r[9]) if r[9] is not None else None
            cad = float(r[8]) if r[8] is not None else None
            stride, gct, vosc, vratio, ate, load, z4_m, vo2_act, elap_m = (None,) * 9
            if r[11]:
                try:
                    raw = json.loads(r[11])
                    stride = round(float(raw["avgStrideLength"]), 1) if raw.get("avgStrideLength") else None
                    gct = round(float(raw["avgGroundContactTime"]), 1) if raw.get("avgGroundContactTime") else None
                    vosc = round(float(raw["avgVerticalOscillation"]), 2) if raw.get("avgVerticalOscillation") else None
                    vratio = round(float(raw["avgVerticalRatio"]), 2) if raw.get("avgVerticalRatio") else None
                    ate = round(float(raw["aerobicTrainingEffect"]), 1) if raw.get("aerobicTrainingEffect") else None
                    load = round(float(raw["activityTrainingLoad"]), 0) if raw.get("activityTrainingLoad") else None
                    z4_m = round((float(raw.get("hrTimeInZone_4") or 0) + float(raw.get("hrTimeInZone_5") or 0)) / 60.0, 1)
                    vo2_act = round(float(raw["vO2MaxValue"]), 1) if raw.get("vO2MaxValue") else None
                    elap_m = round(float(raw.get("elapsedDuration") or dur * 60.0) / 60.0, 1)
                    if pw is None and raw.get("avgPower"):
                        pw = float(raw["avgPower"])
                except Exception:
                    pass
            # Running Effectiveness (RE) = speed (m/s) / (W / kg)  [~0.90-1.05 typical, higher = more speed per W/kg]
            re_val = round(speed_m_s / (pw / mass_kg), 3) if (pw and pw > 100) else None
            form_series.append({
                "date": str(r[0]),
                "start_time": str(r[1] or ""),
                "name": str(r[2] or "Run"),
                "dist_mi": round(dist_km * 0.621371, 2),
                "duration_min": round(dur, 1),
                "pace_str": _fmt_pace(float(r[5])),
                "pace_min": round(float(r[5]), 2),
                "avg_hr": round(hr, 0),
                "max_hr": round(float(r[7]), 0) if r[7] else None,
                "ef": round(ef, 3),
                "re": re_val,
                "cadence": round(cad, 1) if cad else None,
                "power_w": round(pw, 0) if pw else None,
                "calories": round(float(r[10]), 0) if r[10] else None,
                "stride_cm": stride,
                "gct_ms": gct,
                "vosc_cm": vosc,
                "vratio_pct": vratio,
                "aerobic_te": ate,
                "load": load,
                "z4_min": z4_m,
                "vo2_act": vo2_act,
                "elapsed_min": elap_m,
            })

        # Keep compact form series (last 180 runs so HTML stays nimble & fast)
        data["running_form_series"] = form_series[-180:]
        if len(form_series) >= 1:
            data["latest_run"] = form_series[-1]
        if len(form_series) >= 2:
            data["prev_run"] = form_series[-2]
            # Check if latest 2 runs are consecutive days (today OR yesterday so next-morning recovery reflects B2B load)
            try:
                from datetime import date as _date
                d1 = _date.fromisoformat(form_series[-1]["date"])
                d2 = _date.fromisoformat(form_series[-2]["date"])
                d_tgt = _date.fromisoformat(target_date)
                days_since_last = (d_tgt - d1).days
                data["b2b_runs"] = (d1 - d2).days == 1 and 0 <= days_since_last <= 1
                data["b2b_days_since"] = days_since_last if data["b2b_runs"] else None
            except Exception:
                pass

        # Running form summary (recent 5 vs 2026 avg vs all-time)
        def _avg_field(items: list[dict[str, Any]], key: str, digits: int = 2) -> float | None:
            vals = [x[key] for x in items if x.get(key) is not None]
            return round(sum(vals) / len(vals), digits) if vals else None

        r_recent = form_series[-5:]
        r_2026 = [x for x in form_series if x["date"].startswith("2026")]
        data["running_form_summary"] = {
            "n_total": len(form_series),
            "n_form": sum(1 for x in form_series if x.get("gct_ms") is not None),
            "recent5": {
                "ef": _avg_field(r_recent, "ef", 3),
                "re": _avg_field(r_recent, "re", 3),
                "cadence": _avg_field(r_recent, "cadence", 1),
                "stride_cm": _avg_field(r_recent, "stride_cm", 1),
                "gct_ms": _avg_field(r_recent, "gct_ms", 1),
                "vosc_cm": _avg_field(r_recent, "vosc_cm", 2),
                "vratio_pct": _avg_field(r_recent, "vratio_pct", 2),
                "power_w": _avg_field(r_recent, "power_w", 0),
                "pace_str": _fmt_pace(_avg_field(r_recent, "pace_min", 2)),
            },
            "y2026": {
                "ef": _avg_field(r_2026, "ef", 3),
                "re": _avg_field(r_2026, "re", 3),
                "cadence": _avg_field(r_2026, "cadence", 1),
                "stride_cm": _avg_field(r_2026, "stride_cm", 1),
                "gct_ms": _avg_field(r_2026, "gct_ms", 1),
                "vosc_cm": _avg_field(r_2026, "vosc_cm", 2),
                "vratio_pct": _avg_field(r_2026, "vratio_pct", 2),
                "power_w": _avg_field(r_2026, "power_w", 0),
                "pace_str": _fmt_pace(_avg_field(r_2026, "pace_min", 2)),
            },
        }

        # Today's nutrition + 7-day nutrition summary & Daily Nutrition Score (0-100)
        def _score_nutrition_day(kcal: float, prot: float, fiber: float, sugar: float, sod: float) -> int:
            if kcal <= 0:
                return 0
            # Protein (30 pts): target >= 110g (or >= 18% of kcal)
            p_pts = min(30.0, (prot / 110.0) * 30.0)
            # Fiber (25 pts): target >= 28g
            f_pts = min(25.0, (fiber / 28.0) * 25.0)
            # Fueling adequacy (20 pts): sweet spot 1900-2900 kcal
            if 1900 <= kcal <= 2900:
                k_pts = 20.0
            elif kcal < 1900:
                k_pts = max(4.0, (kcal / 1900.0) * 20.0)
            else:
                k_pts = max(8.0, 20.0 - (kcal - 2900.0) / 120.0)
            # Sodium & Sugar moderation (25 pts)
            sod_pen = max(0.0, (sod - 2600.0) / 200.0) * 3.0 if sod > 0 else 0.0
            sug_pen = max(0.0, (sugar - 45.0) / 10.0) * 2.5
            m_pts = max(0.0, 25.0 - sod_pen - sug_pen)
            return int(round(max(10.0, min(100.0, p_pts + f_pts + k_pts + m_pts))))

        n_row = _safe_q1(cur, """
            SELECT COUNT(*), COALESCE(SUM(calories),0), COALESCE(SUM(protein_g),0),
                   COALESCE(SUM(carbs_g),0), COALESCE(SUM(fat_g),0), COALESCE(SUM(fiber_g),0),
                   COALESCE(SUM(sugar_g),0), COALESCE(SUM(sodium_mg),0)
            FROM nutrition_logs WHERE date = ?
        """, (target_date,))
        today_items = _safe_qa(cur, """
            SELECT logged_at, meal_name, calories, protein_g, carbs_g, fiber_g, sodium_mg
            FROM nutrition_logs WHERE date = ? ORDER BY logged_at ASC
        """, (target_date,))
        n7_rows = _safe_qa(cur, """
            SELECT date, SUM(calories), SUM(protein_g), SUM(carbs_g), SUM(fat_g),
                   SUM(fiber_g), SUM(sugar_g), SUM(sodium_mg)
            FROM nutrition_logs
            WHERE date >= date(?, '-7 days') AND date <= ?
            GROUP BY date
            HAVING SUM(calories) >= 900
            ORDER BY date DESC
        """, (target_date, target_date))
        n7_scores = [
            _score_nutrition_day(float(r[1] or 0), float(r[2] or 0), float(r[5] or 0), float(r[6] or 0), float(r[7] or 0))
            for r in n7_rows
        ]
        last_full = n7_rows[0] if n7_rows else None
        if n_row:
            tk, tp, tc, tfat, tfib, tsug, tsod = [float(x or 0) for x in n_row[1:]]
            t_score = _score_nutrition_day(tk, tp, tfib, tsug, tsod)
            data["today_nutrition"] = {
                "entries": int(n_row[0]),
                "kcal": round(tk, 0),
                "protein_g": round(tp, 1),
                "carbs_g": round(tc, 1),
                "fat_g": round(tfat, 1),
                "fiber_g": round(tfib, 1),
                "sugar_g": round(tsug, 1),
                "sodium_mg": round(tsod, 0),
                "score": t_score,
                "score_7d": round(sum(n7_scores) / len(n7_scores), 0) if n7_scores else t_score,
                "avg7_kcal": round(sum(float(r[1] or 0) for r in n7_rows) / len(n7_rows), 0) if n7_rows else round(tk, 0),
                "avg7_protein_g": round(sum(float(r[2] or 0) for r in n7_rows) / len(n7_rows), 1) if n7_rows else round(tp, 1),
                "avg7_fiber_g": round(sum(float(r[5] or 0) for r in n7_rows) / len(n7_rows), 1) if n7_rows else round(tfib, 1),
                "last_full_date": str(last_full[0]) if last_full else target_date,
                "last_full_score": n7_scores[0] if n7_scores else t_score,
                "items": [
                    {
                        "time": str(it[0] or "")[11:16],
                        "meal": str(it[1] or "Meal"),
                        "kcal": round(float(it[2] or 0), 0),
                        "protein_g": round(float(it[3] or 0), 1),
                        "carbs_g": round(float(it[4] or 0), 1),
                        "fiber_g": round(float(it[5] or 0), 1),
                        "sodium_mg": round(float(it[6] or 0), 0),
                    }
                    for it in today_items
                ],
            }

        # Acute (7d) vs Chronic (28d) Training Load & ACWR (last 60 days of WHOOP daily_strain + Garmin run miles)
        w90 = _safe_qa(cur, """
            SELECT date, COALESCE(day_strain, 0.0), recovery_score, rhr_bpm, hrv_rmssd_ms,
                   sleep_duration_min, deep_min, rem_min, recovery_zone
            FROM daily_whoop
            ORDER BY date DESC LIMIT 90
        """)
        w90 = list(reversed(w90))
        strains = [float(r[1]) for r in w90]
        acwr_series: list[dict[str, Any]] = []
        for i in range(len(w90)):
            if i < 27:
                continue
            ac = sum(strains[i - 6 : i + 1]) / 7.0
            ch = sum(strains[i - 27 : i + 1]) / 28.0
            ratio = ac / ch if ch > 0.5 else 1.0
            acwr_series.append({
                "date": str(w90[i][0]),
                "strain": round(strains[i], 1),
                "acute": round(ac, 2),
                "chronic": round(ch, 2),
                "acwr": round(ratio, 2),
            })
        if acwr_series:
            last_a = acwr_series[-1]
            rat = last_a["acwr"]
            st_lbl = (
                "Overload Risk (>1.4)" if rat > 1.4 else (
                    "Ramping High (1.25–1.4)" if rat > 1.25 else (
                        "Sweet Spot (0.85–1.25)" if rat >= 0.85 else "Fresh / Underloaded (<0.85)"
                    )
                )
            )
            data["acwr"] = {
                "acute_7d": last_a["acute"],
                "chronic_28d": last_a["chronic"],
                "ratio": rat,
                "status": st_lbl,
                "series": acwr_series[-60:],
            }

        # 30-day Daily Trends
        run_mi_by_date = dict(
            _safe_qa(cur, """
                SELECT date, ROUND(SUM(distance_km)*0.621371, 2)
                FROM activities
                WHERE source='garmin' AND LOWER(activity_type) LIKE '%run%' AND distance_km > 0
                GROUP BY date
            """)
        )
        vo2_by_date = dict(
            _safe_qa(cur, "SELECT date, vo2_max FROM daily_garmin WHERE vo2_max IS NOT NULL")
        )
        pvo2_by_date = dict(
            _safe_qa(cur, "SELECT date, vo2_max FROM daily_google WHERE vo2_max IS NOT NULL")
        )
        daily_30 = []
        for r in w90[-30:]:
            dstr = str(r[0])
            daily_30.append({
                "date": dstr,
                "label": dstr[5:],
                "recovery": round(float(r[2]), 1) if r[2] is not None else None,
                "rhr": round(float(r[3]), 1) if r[3] is not None else None,
                "hrv": round(float(r[4]), 1) if r[4] is not None else None,
                "sleep_h": round(float(r[5]) / 60.0, 2) if r[5] is not None else None,
                "restorative_m": round(float((r[6] or 0) + (r[7] or 0)), 0) if (r[6] is not None or r[7] is not None) else None,
                "strain": round(float(r[1]), 1),
                "run_mi": float(run_mi_by_date.get(dstr, 0.0)),
                "vo2_g": float(vo2_by_date[dstr]) if dstr in vo2_by_date else None,
                "vo2_p": float(pvo2_by_date[dstr]) if dstr in pvo2_by_date else None,
            })

        # Monthly Trends (last 24 months)
        m_whoop = _safe_qa(cur, """
            SELECT substr(date,1,7) ym, COUNT(*), AVG(recovery_score), AVG(rhr_bpm), AVG(hrv_rmssd_ms),
                   AVG(sleep_duration_min)/60.0, AVG(day_strain),
                   SUM(CASE WHEN recovery_zone='green' THEN 1 ELSE 0 END)*100.0/NULLIF(COUNT(recovery_score),0)
            FROM daily_whoop GROUP BY ym ORDER BY ym DESC LIMIT 24
        """)
        m_runs = dict(_safe_qa(cur, """
            SELECT substr(date,1,7) ym, ROUND(SUM(distance_km)*0.621371, 1)
            FROM activities WHERE source='garmin' AND LOWER(activity_type) LIKE '%run%' AND distance_km > 0
            GROUP BY ym
        """))
        m_hrs = dict(_safe_qa(cur, """
            SELECT substr(date,1,7) ym, ROUND(SUM(duration_min)/60.0, 1)
            FROM activities WHERE source='whoop' AND duration_min > 0
            GROUP BY ym
        """))
        m_vo2_g = dict(_safe_qa(cur, "SELECT substr(date,1,7) ym, ROUND(AVG(vo2_max), 1) FROM daily_garmin WHERE vo2_max IS NOT NULL GROUP BY ym"))
        m_vo2_p = dict(_safe_qa(cur, "SELECT substr(date,1,7) ym, ROUND(AVG(vo2_max), 1) FROM daily_google WHERE vo2_max IS NOT NULL GROUP BY ym"))
        monthly_24 = []
        for r in reversed(m_whoop):
            ym = str(r[0])
            monthly_24.append({
                "label": ym,
                "days": int(r[1]),
                "recovery": round(float(r[2]), 1) if r[2] is not None else None,
                "rhr": round(float(r[3]), 1) if r[3] is not None else None,
                "hrv": round(float(r[4]), 1) if r[4] is not None else None,
                "sleep_h": round(float(r[5]), 2) if r[5] is not None else None,
                "strain": round(float(r[6]), 1) if r[6] is not None else None,
                "green_pct": round(float(r[7]), 0) if r[7] is not None else None,
                "run_mi": float(m_runs.get(ym, 0.0)),
                "active_h": float(m_hrs.get(ym, 0.0)),
                "vo2_g": float(m_vo2_g[ym]) if ym in m_vo2_g else None,
                "vo2_p": float(m_vo2_p[ym]) if ym in m_vo2_p else None,
            })

        # Annual Trends (2020-2026)
        y_runs = dict(_safe_qa(cur, """
            SELECT substr(date,1,4) yr, ROUND(SUM(distance_km)*0.621371, 1)
            FROM activities WHERE source='garmin' AND LOWER(activity_type) LIKE '%run%' AND distance_km > 0
            GROUP BY yr
        """))
        y_run_cnt = dict(_safe_qa(cur, """
            SELECT substr(date,1,4) yr, COUNT(*)
            FROM activities WHERE source='garmin' AND LOWER(activity_type) LIKE '%run%' AND distance_km > 1.5
            GROUP BY yr
        """))
        y_vo2_g = dict(_safe_qa(cur, "SELECT substr(date,1,4) yr, ROUND(AVG(vo2_max), 1) FROM daily_garmin WHERE vo2_max IS NOT NULL GROUP BY yr"))
        y_vo2_p = dict(_safe_qa(cur, "SELECT substr(date,1,4) yr, ROUND(AVG(vo2_max), 1) FROM daily_google WHERE vo2_max IS NOT NULL GROUP BY yr"))
        y_whoop = {
            str(r[0]): r
            for r in _safe_qa(cur, """
                SELECT substr(date,1,4) yr, COUNT(*), AVG(recovery_score), AVG(rhr_bpm), AVG(hrv_rmssd_ms),
                       AVG(sleep_duration_min)/60.0, AVG(day_strain),
                       SUM(CASE WHEN recovery_zone='green' THEN 1 ELSE 0 END)*100.0/NULLIF(COUNT(recovery_score),0)
                FROM daily_whoop GROUP BY yr
            """)
        }
        all_years = sorted(set(list(y_runs.keys()) + list(y_whoop.keys()) + list(y_vo2_g.keys())))
        annual = []
        for yr in all_years:
            if yr < "2020":
                continue
            wr = y_whoop.get(yr)
            annual.append({
                "label": yr,
                "days": int(wr[1]) if wr else 0,
                "recovery": round(float(wr[2]), 1) if (wr and wr[2] is not None) else None,
                "rhr": round(float(wr[3]), 1) if (wr and wr[3] is not None) else None,
                "hrv": round(float(wr[4]), 1) if (wr and wr[4] is not None) else None,
                "sleep_h": round(float(wr[5]), 2) if (wr and wr[5] is not None) else None,
                "strain": round(float(wr[6]), 1) if (wr and wr[6] is not None) else None,
                "green_pct": round(float(wr[7]), 0) if (wr and wr[7] is not None) else None,
                "run_mi": float(y_runs.get(yr, 0.0)),
                "runs": int(y_run_cnt.get(yr, 0)),
                "vo2_g": float(y_vo2_g[yr]) if yr in y_vo2_g else None,
                "vo2_p": float(y_vo2_p[yr]) if yr in y_vo2_p else None,
            })
        data["trends"] = {"daily_30d": daily_30, "monthly_24m": monthly_24, "annual": annual}

        # Pixel 2s HR trace for target_date + Body Battery
        raw_hr = _safe_qa(cur, "SELECT ts_est, bpm FROM pixel_hr_2s WHERE date_est = ? ORDER BY ts_est", (target_date,))
        if raw_hr:
            bins: dict[int, list[float]] = {}
            for ts_s, bpm in raw_hr:
                try:
                    hh = int(str(ts_s)[11:13])
                    mm = int(str(ts_s)[14:16])
                    b = hh * 60 + (mm // 5) * 5
                    bins.setdefault(b, []).append(float(bpm))
                except Exception:
                    continue
            trace = [
                {
                    "min": b,
                    "label": f"{b // 60:02d}:{b % 60:02d}",
                    "avg": round(sum(bins[b]) / len(bins[b]), 1),
                    "max": round(max(bins[b]), 0),
                }
                for b in sorted(bins)
            ]
            data["hr_trace"] = trace
            slp_vals = [float(v) for ts_s, v in raw_hr if "T01:" <= str(ts_s)[10:14] <= "T05:"]
            pre_vals = [float(v) for ts_s, v in raw_hr if "T09:" <= str(ts_s)[10:14] <= "T10:"]
            p3_vals = [float(v) for ts_s, v in raw_hr if "T15:" <= str(ts_s)[10:14] <= "T16:"]
            hr_stats: dict[str, Any] = {
                "samples": len(raw_hr),
                "start_ts": str(raw_hr[0][0])[11:16],
                "end_ts": str(raw_hr[-1][0])[11:16],
                "overnight_avg": round(sum(slp_vals) / len(slp_vals), 1) if slp_vals else None,
                "pre_awake_avg": round(sum(pre_vals) / len(pre_vals), 1) if pre_vals else None,
                "post_3pm_avg": round(sum(p3_vals) / len(p3_vals), 1) if p3_vals else None,
                "drift_bpm": None,
                "drift_pct": None,
                "run_pixel_avg": None,
            }
            lr = data["latest_run"]
            if lr and lr["date"] == target_date and len(lr["start_time"]) >= 16:
                st_min = int(lr["start_time"][11:13]) * 60 + int(lr["start_time"][14:16])
                en_min = st_min + int(round(lr.get("elapsed_min") or lr["duration_min"]))
                mid_min = st_min + (en_min - st_min) / 2.0
                dur_vals, h1_vals, h2_vals = [], [], []
                for ts_s, v in raw_hr:
                    mm_tot = int(str(ts_s)[11:13]) * 60 + int(str(ts_s)[14:16])
                    if st_min <= mm_tot <= en_min:
                        dur_vals.append(float(v))
                        if mm_tot >= st_min + 5 and mm_tot <= mid_min:
                            h1_vals.append(float(v))
                        elif mm_tot > mid_min:
                            h2_vals.append(float(v))
                if dur_vals:
                    hr_stats["run_pixel_avg"] = round(sum(dur_vals) / len(dur_vals), 1)
                if h1_vals and h2_vals:
                    m1 = sum(h1_vals) / len(h1_vals)
                    m2 = sum(h2_vals) / len(h2_vals)
                    hr_stats["drift_bpm"] = round(m2 - m1, 1)
                    hr_stats["drift_pct"] = round((m2 / m1 - 1.0) * 100.0, 1)
                hr_stats["run_st_min"] = st_min
                hr_stats["run_en_min"] = en_min
            data["hr_stats"] = hr_stats

            rec_now = wd.get("recovery") or 70.0
            slp_perf = wd.get("sleep_performance") or 82.0
            wake_charge = min(100.0, max(35.0, 0.52 * rec_now + 0.36 * slp_perf + 13.0))
            bb_curve, bb_stats = _compute_body_battery(wake_charge, trace, hr_stats.get("overnight_avg"))
            data["body_battery_curve"] = bb_curve
            data["body_battery"] = bb_stats

        # Compute Daily Readiness (0-100), Training Readiness (0-100), Verdict (PUSH/BUILD/MAINTAIN/CHILL) & Suggested Workouts
        rec_now = wd.get("recovery") or 70.0
        rhr_now = wd.get("rhr") or 40.0
        hrv_now = wd.get("hrv") or 135.0
        rhr_28 = (data["whoop_28d"].get("rhr") or 40.5)
        hrv_28 = (data["whoop_28d"].get("hrv") or 136.0)
        slp_perf = wd.get("sleep_performance") or 82.0
        slp_h_now = wd.get("sleep_h") if wd.get("sleep_h") is not None else 7.0
        ill_risk = float(illness.get("current_risk_pct", 26.5))

        rhr_score = max(0.0, min(100.0, 70.0 - (rhr_now - rhr_28) * 10.0))
        hrv_score = max(0.0, min(100.0, 70.0 + (hrv_now - hrv_28) * 1.8))
        short_sleep_pen = max(0.0, (6.5 - float(slp_h_now)) * 8.0)
        daily_score = round(
            max(
                10.0,
                min(
                    99.0,
                    0.50 * rec_now
                    + 0.18 * rhr_score
                    + 0.18 * hrv_score
                    + 0.14 * slp_perf
                    - short_sleep_pen
                    - max(0.0, ill_risk - 40.0) * 0.4,
                ),
            )
        )
        acwr_ratio = float(data["acwr"].get("ratio") or 1.0)
        acwr_score = 92.0 if 0.85 <= acwr_ratio <= 1.25 else (76.0 if acwr_ratio < 0.85 else (60.0 if acwr_ratio <= 1.4 else 38.0))
        rest_score = min(100.0, ((wd.get("restorative_min") or 240.0) / 241.5) * 85.0)
        b2b_pen = 12.0 if data["b2b_runs"] else 0.0
        raw_train = 0.62 * daily_score + 0.22 * acwr_score + 0.16 * rest_score - b2b_pen
        # Guardrail: on Yellow/Red mornings (<67% WHOOP), ACWR/restorative sleep cannot inflate Training Readiness far above Daily Readiness
        if rec_now < 67.0:
            cap = daily_score - 2.0 if data["b2b_runs"] else daily_score + 4.0
            raw_train = min(raw_train, cap)
        train_score = round(max(10.0, min(99.0, raw_train)))

        if train_score >= 78 and not data["b2b_runs"]:
            verdict, vcol, vsum = "PUSH", "green", "Green light for quality threshold, tempo, or longer aerobic effort before 3 PM."
        elif train_score >= 62:
            verdict, vcol, vsum = "BUILD", "blue", "Strong readiness for controlled Zone 2/3 aerobic work or productive strength training."
        elif train_score >= 45:
            verdict, vcol, vsum = "MAINTAIN", "amber", "Moderate load or back-to-back legs — favor strength, light cycling spin, or easy recovery movement."
        else:
            verdict, vcol, vsum = "CHILL", "red", "Prioritize rest, mobility, hydration, low sodium (<3g), and ≥7.5h sleep tonight."

        if data["b2b_runs"]:
            b2b_note = (
                "Recovery day after back-to-back runs (past 2 days) — favor strength, easy bike, or rest."
                if data.get("b2b_days_since") == 1
                else "Back-to-back runs logged (yesterday + today) — legs need a non-impact day next."
            )
        else:
            b2b_note = "No back-to-back running overload."

        data["readiness"] = {
            "daily_score": daily_score,
            "training_score": train_score,
            "verdict": verdict,
            "verdict_color": vcol,
            "summary": vsum,
            "b2b_note": b2b_note,
        }

        # Suggested Workouts tailored to Verdict & b2b status
        if data["b2b_runs"] or verdict in ("MAINTAIN", "CHILL"):
            data["suggested_workouts"] = [
                {
                    "rank": "Primary Pick",
                    "badge": "CHILL / STRENGTH",
                    "title": "40-Min Hypertrophy / Core Strength",
                    "cue": "Target WHOOP Strain 8–11 · HR 105–125 bpm · Upper/Core focus to rest running legs",
                    "impact": "+1.75% causal next-day recovery lift & +6.6 min sleep (DML verified)",
                },
                {
                    "rank": "Cardio Alternative",
                    "badge": "LOW IMPACT",
                    "title": "30-Min Easy Zone-2 Bike Spin",
                    "cue": "HR 128–142 bpm · High cadence (85–95 rpm) · Zero impact",
                    "impact": "Preserves running efficiency (+0.0103 EF, p=0.031) & cadence (+1.69 spm)",
                },
                {
                    "rank": "Pure Recovery",
                    "badge": "CHILL",
                    "title": "35-Min Brisk Walk + Mobility",
                    "cue": "Keep strain <8 · Ideal post-meal walk to flatten glucose spikes",
                    "impact": "Pulls tomorrow RHR down ~−0.4 bpm and restores Body Battery",
                },
            ]
        elif verdict == "PUSH":
            data["suggested_workouts"] = [
                {
                    "rank": "Primary Pick",
                    "badge": "PUSH",
                    "title": "45–50 Min Threshold / Progression Run",
                    "cue": "Warmup 15m Z2 → 20m @ 8:35–8:50/mi (LT ~8:44/mi, HR 160–168) → 10m cooldown · Start before 12 PM",
                    "impact": "Highest VO2 Max stimulus (8.2-wk carryover); morning start saves +1.2 bpm overnight RHR",
                },
                {
                    "rank": "Hybrid Option",
                    "badge": "BUILD",
                    "title": "50-Min Steady Aerobic Run (5–6 mi)",
                    "cue": "HR 148–158 bpm · Smooth cadence ≥164 spm · Focus on tall posture & <270 ms GCT",
                    "impact": "Builds aerobic base with minimal cardiac drift",
                },
                {
                    "rank": "Strength Option",
                    "badge": "BUILD",
                    "title": "45-Min Full-Body Strength + 15m Bike",
                    "cue": "Compound lifts + easy spin flush · Finish before 8 PM",
                    "impact": "Lifts next-day recovery while keeping VO2 cadence sharp",
                },
            ]
        else:
            data["suggested_workouts"] = [
                {
                    "rank": "Primary Pick",
                    "badge": "BUILD",
                    "title": "40–45 Min Controlled Aerobic Run (4.5–5 mi)",
                    "cue": "Keep 100% Z2/Z3 (HR 146–158 bpm, cap <164) · Pace ~9:05–9:25/mi · Start 6 AM–12 PM",
                    "impact": "Clean aerobic base gain without digging a fatigue hole",
                },
                {
                    "rank": "Cross-Train Pick",
                    "badge": "BUILD",
                    "title": "45-Min Strength or Endurance Cycling",
                    "cue": "Strain 10–12 · Great for preserving running economy with zero joint pounding",
                    "impact": "Protects Green recovery streak for tomorrow",
                },
                {
                    "rank": "Light Option",
                    "badge": "CHILL",
                    "title": "30-Min Active Walk + Stretching",
                    "cue": "Easy parasympathetic flush · Pair after highest-carb meal",
                    "impact": "Maximizes tomorrow's Green recovery odds",
                },
            ]

        # Peak Fitness Proximity vs Aug-Oct 2026 Peak
        w7d = data["whoop_7d"]
        g_cur = data["vo2"].get("garmin_latest") or 49.0
        rhr_cur = w7d.get("rhr") or wd.get("rhr") or 40.0
        hrv_cur = w7d.get("hrv") or wd.get("hrv") or 135.0
        rec_cur = w7d.get("recovery") or wd.get("recovery") or 70.0
        ef_cur = data["running_form_summary"]["recent5"].get("ef") or 1.12
        data["peak_proximity"] = {
            "ef_pct": round(min(100.0, ef_cur / 1.130 * 100.0), 1),
            "ef_val": f"{ef_cur:.3f} vs 1.130",
            "rec_pct": round(min(100.0, rec_cur / 73.2 * 100.0), 1),
            "rec_val": f"{rec_cur:.1f}% vs 73.2%",
            "vo2_pct": round(min(100.0, g_cur / 50.7 * 100.0), 1),
            "vo2_val": f"{g_cur:.1f} vs 50.7",
            "rhr_pct": round(max(0.0, min(100.0, (44.0 - rhr_cur) / (44.0 - 37.0) * 100.0)), 1),
            "rhr_val": f"{rhr_cur:.1f} vs 37.0 bpm",
            "hrv_pct": round(min(100.0, hrv_cur / 146.0 * 100.0), 1),
            "hrv_val": f"{hrv_cur:.1f} vs 146.0 ms",
        }
        data["peak_proximity"]["overall_pct"] = round(
            data["peak_proximity"]["ef_pct"] * 0.25
            + data["peak_proximity"]["rec_pct"] * 0.20
            + data["peak_proximity"]["vo2_pct"] * 0.25
            + data["peak_proximity"]["rhr_pct"] * 0.15
            + data["peak_proximity"]["hrv_pct"] * 0.15
        )

    return data


COCKPIT_JS_TEMPLATE = r"""
const DATA = __PAYLOAD__;
const LIVE = DATA.live || {};
const MEALS = DATA.meals || [];
const ILLNESS = DATA.illness || { current_risk_pct: 26.5, current_alert_level: "LOW" };
const DEFAULT_RL_HTML = __DEFAULT_RL_HTML__;

function switchTab(id) {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === id));
  document.querySelectorAll(".tab-pane").forEach(p => p.classList.toggle("active", p.id === "tab-" + id));
}

function fmtTime(totalMin) {
  const s = Math.round(totalMin * 60);
  const h = Math.floor(s / 3600);
  const rem = s % 3600;
  const m = Math.floor(rem / 60);
  const sec = rem % 60;
  const pad = n => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(sec)}` : `${m}:${pad(sec)}`;
}

function fmtClock(hrFloat) {
  const h = Math.floor(hrFloat);
  const m = Math.round((hrFloat - h) * 60);
  const ampm = h >= 12 ? "PM" : "AM";
  const h12 = h % 12 === 0 ? 12 : h % 12;
  return `${h12}:${String(m).padStart(2, "0")} ${ampm}`;
}

function vdotTimeMin(vdot, distM) {
  let lo = 10, hi = 420;
  for (let i = 0; i < 50; i++) {
    const t = 0.5 * (lo + hi);
    const v = distM / t;
    const vo2Cost = -4.60 + 0.182258 * v + 0.000104 * v * v;
    const pct = 0.8 + 0.1894393 * Math.exp(-0.012778 * t) + 0.2989558 * Math.exp(-0.1932605 * t);
    if (vo2Cost / pct > vdot) lo = t; else hi = t;
  }
  return 0.5 * (lo + hi);
}

function hill(x, k, s = 1.2) {
  if (x <= 0) return 0;
  const xs = Math.pow(x, s);
  return xs / (xs + Math.pow(k, s));
}

function updateMorningAdvice() {
  const travel = document.getElementById("chkTravel").checked;
  const banner = document.getElementById("morningRlBanner");
  if (travel) {
    banner.innerHTML = "<strong>✈️ Travel / Break Mode (Spain):</strong> Aim for <strong>minimum effective dose</strong> — 2–3 easy 25–35 min morning runs (or hotel bike spins) + 2 short lifts across 14 days, plus daily 12k–20k sightseeing steps. Watch tapas sodium (&lt;3g) and take a 15-min <em>paseo</em> after paella/bread.";
  } else {
    banner.innerHTML = DEFAULT_RL_HTML;
  }
}

function updateWorkoutSim() {
  const sport = document.getElementById("simSport").value;
  const hr = parseFloat(document.getElementById("slStartHr").value);
  const slp = parseFloat(document.getElementById("slSimSleep").value);
  const sod = parseFloat(document.getElementById("slSimSod").value);
  const social = document.getElementById("chkSimSocial").checked;
  const video = document.getElementById("chkSimVideo").checked;
  const wfh = document.getElementById("chkSimWfh").checked;

  document.getElementById("lblStartHr").textContent = fmtClock(hr);
  document.getElementById("lblSimSleep").textContent = slp.toFixed(2).replace(/\.00$/, "") + " h";
  document.getElementById("lblSimSod").textContent = sod.toLocaleString() + " mg";

  const modeMap = {
    rest:     { rec: 2.2,  rhr: -0.4,  hrv: 2.5,  rem: 0,   deep: 0,   taxPerHr: 0.03,  name: "Rest / Walk" },
    walk:     { rec: 1.6,  rhr: -0.2,  hrv: 1.5,  rem: 1.0, deep: 1.0, taxPerHr: 0.03,  name: "Long Walk" },
    strength: { rec: 1.75, rhr: -0.26, hrv: 1.2,  rem: 1.5, deep: 2.0, taxPerHr: 0.079, name: "Strength" },
    cycle:    { rec: -0.8, rhr: 0.4,   hrv: -0.8, rem: 1.5, deep: 1.5, taxPerHr: 0.072, name: "Cycling" },
    run_easy: { rec: -2.4, rhr: 0.9,   hrv: -1.3, rem: 3.5, deep: 0.5, taxPerHr: 0.097, name: "Easy Run" },
    run_hard: { rec: -4.1, rhr: 1.45,  hrv: -1.8, rem: 3.5, deep: 1.0, taxPerHr: 0.097, name: "Hard Run" },
  }[sport];

  const hrsLater = Math.max(0, hr - 10);
  const timingRhr = (sport === "rest" || sport === "walk") ? 0 : hrsLater * modeMap.taxPerHr;
  const nightHit = hr >= 20 ? { rec: -4.2, rhr: 0.85, hrv: -2.2, rem: -10.5 } : { rec: 0, rhr: 0, hrv: 0, rem: 0 };

  const dRec = modeMap.rec + (slp - 7.05) * 2.1 + (sod > 3000 ? -2.2 : 0) + (social ? 3.8 : 0) + (video ? -4.3 : 0) + (wfh ? -4.4 : 0) + nightHit.rec - (hrsLater * 0.25);
  const dRhr = modeMap.rhr + timingRhr + (sod > 3000 ? 0.63 : 0) + (social ? -0.59 : 0) + (wfh ? 0.45 : 0) + nightHit.rhr;
  const dHrv = modeMap.hrv - hrsLater * 0.23 + (slp - 7.05) * 1.23 + (social ? 2.4 : 0) + (wfh ? -3.1 : 0) + nightHit.hrv;

  const baseRec = (LIVE.whoop && LIVE.whoop.recovery) ? LIVE.whoop.recovery : 71.3;
  const baseRhr = (LIVE.whoop && LIVE.whoop.rhr) ? LIVE.whoop.rhr : 40.1;
  const recPred = Math.max(15, Math.min(98, baseRec + dRec));
  const rhrPred = Math.max(33, Math.min(54, baseRhr + dRhr));
  const remDeep = Math.max(180, Math.round(241.5 + modeMap.rem + modeMap.deep + (slp - 7.05) * 28 + nightHit.rem));

  const zone = recPred >= 67 ? "🟢 GREEN" : (recPred >= 34 ? "🟡 YELLOW" : "🔴 RED");
  document.getElementById("simOutRec").textContent = Math.round(recPred) + "%";
  document.getElementById("simOutZone").textContent = zone;
  document.getElementById("simOutRhr").textContent = (dRhr >= 0 ? "+" : "") + dRhr.toFixed(2);
  document.getElementById("simOutRhrAbs").textContent = `~${rhrPred.toFixed(1)} bpm est.`;
  document.getElementById("simOutHrv").textContent = (dHrv >= 0 ? "+" : "") + dHrv.toFixed(1) + " ms";
  document.getElementById("simOutSleepStage").textContent = remDeep + " m";

  let msg = "";
  if (hr >= 20 && sport !== "rest") {
    msg = `<strong>⚠️ Past 8 PM Hard Cutoff:</strong> Working out at ${fmtClock(hr)} adds a verified overnight recovery hit (−5.4% Rec, −10.5m REM, +1.67 bpm run RHR). Move earlier if possible.`;
  } else if (hr >= 15 && sport.startsWith("run")) {
    msg = `<strong>Afternoon Run Note:</strong> Your pace stays sharp, but starting at ${fmtClock(hr)} typically adds ~<strong>+${timingRhr.toFixed(2)} bpm</strong> to tomorrow&rsquo;s RHR vs. a morning run.`;
  } else {
    msg = `<strong>Optimal Execution:</strong> ${modeMap.name} at ${fmtClock(hr)} with ${slp}h sleep positions you for <strong>${Math.round(recPred)}% ${zone}</strong> tomorrow.`;
  }
  document.getElementById("simWorkoutAdvice").innerHTML = msg;
}

function applyTrainPreset(r, w, c, s) {
  document.getElementById("slRun").value = r;
  document.getElementById("slWalk").value = w;
  document.getElementById("slCycle").value = c;
  document.getElementById("slStr").value = s;
  updateTrainingSim();
}

function updateTrainingSim() {
  const r = parseFloat(document.getElementById("slRun").value);
  const w = parseFloat(document.getElementById("slWalk").value);
  const c = parseFloat(document.getElementById("slCycle").value);
  const s = parseFloat(document.getElementById("slStr").value);
  document.getElementById("lblRun").textContent = r.toFixed(1) + " h";
  document.getElementById("lblWalk").textContent = w.toFixed(1) + " h";
  document.getElementById("lblCycle").textContent = c.toFixed(1) + " h";
  document.getElementById("lblStr").textContent = s.toFixed(1) + " h";

  const vo2Lift = 10.74 * hill(r, 5.17) + 6.47 * hill(w * 0.9, 1.91);
  const baseLift = 10.74 * hill(1.7, 5.17) + 6.47 * hill(1.35 * 0.9, 1.91);
  const projVo2 = Math.max(46.0, Math.min(56.5, 49.0 + (vo2Lift - baseLift) * 0.95));
  const t5k = vdotTimeMin(projVo2, 5000);
  const tHalf = vdotTimeMin(projVo2, 21097.5);
  const tMara = vdotTimeMin(projVo2, 42195);
  document.getElementById("outVo2").textContent = projVo2.toFixed(1);
  document.getElementById("outVo2Sub").textContent = `${(projVo2 - 49.0) >= 0 ? "+" : ""}${(projVo2 - 49.0).toFixed(1)} vs 49.0`;
  document.getElementById("out5k").textContent = fmtTime(t5k);
  document.getElementById("out5kPace").textContent = fmtTime(t5k / 3.10686) + "/mi";
  document.getElementById("outHalf").textContent = fmtTime(tHalf);
  document.getElementById("outHalfPace").textContent = fmtTime(tHalf / 13.1094) + "/mi";
  document.getElementById("outMara").textContent = fmtTime(tMara);
  document.getElementById("outCadence").textContent = c >= 0.8 ? "Bike +1.7 spm boost" : "Add 1h bike for EF";
  document.getElementById("trainAdvice").innerHTML = `<strong>Total: ${(r + w + c + s).toFixed(1)} hrs/wk.</strong> Running carryover half-life is <strong>~8.2 wks</strong> (slow leak); walking is <strong>~3.6 wks</strong>. On breaks, <strong>cycling (+0.0103 EF, p=0.031)</strong> protects running fitness best.`;
}

function populateMeals() {
  const sel = document.getElementById("selMealPreset");
  MEALS.forEach((m, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `[${m.slot}] ${m.meal} (Score ${m.score}/100 · ${m.kcal} kcal)`;
    sel.appendChild(opt);
  });
}

function applyMealPreset() {
  const idx = document.getElementById("selMealPreset").value;
  if (idx === "") return;
  const m = MEALS[parseInt(idx, 10)];
  if (!m) return;
  document.getElementById("slCarbs").value = Math.min(150, Math.max(10, Math.round((m.carbs_g || 40) / 5) * 5));
  const nm = (m.meal || "").toLowerCase();
  document.getElementById("selFood").value = nm.includes("rice") || nm.includes("pasta")
    ? "rice"
    : (nm.includes("yogurt") || nm.includes("berries")
      ? "fruit"
      : (nm.includes("shake") || nm.includes("salmon") || nm.includes("chicken") ? "protein" : "bread"));
  updateGlucoseSim();
}

function updateGlucoseSim() {
  const food = document.getElementById("selFood").value;
  const carbs = parseFloat(document.getElementById("slCarbs").value);
  const preBg = 102;
  const walk = document.getElementById("chkWalk").checked;
  const buf = document.getElementById("chkProtBuf").checked;
  document.getElementById("lblCarbs").textContent = carbs + " g";

  const excess = { rice: 18.2, liquid: 8.8, bread: 6.3, fruit: 3.8, protein: 0.0, buffered: -6.0 }[food];
  const speed = { rice: 1.0, liquid: 1.35, bread: 0.95, fruit: 1.05, protein: 0.72, buffered: 0.60 }[food];
  const delta = Math.max(4, (11 + 0.56 * carbs + excess) * (walk ? 0.68 : 1.0) * (buf ? 0.84 : 1.0));
  const peak = preBg + delta;

  const pts = [];
  for (let t = 0; t <= 180; t += 10) {
    const shape = (t / (42 / speed)) * Math.exp(1 - t / (42 / speed));
    const val = preBg + delta * Math.max(0, shape) * (t > 60 && walk ? 0.72 : 1.0);
    pts.push({ t, v: val });
  }
  const bg2h = pts.find(p => p.t === 120).v;
  document.getElementById("outPeakBg").textContent = Math.round(peak);
  document.getElementById("outDeltaBg").textContent = `+${Math.round(delta)} mg/dL`;
  document.getElementById("out2hBg").textContent = Math.round(bg2h);
  document.getElementById("outBgBand").textContent = peak <= 140 ? "🟢 Flat" : (peak <= 165 ? "🟡 Mod" : "🔴 High");

  const W = 440, H = 150, pl = 38, pr = 14, pt = 14, pb = 24;
  const maxY = Math.max(165, Math.ceil(peak / 10) * 10 + 10);
  const sx = t => pl + (t / 180) * (W - pl - pr);
  const sy = v => pt + (1 - (v - 70) / (maxY - 70)) * (H - pt - pb);
  const path = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.t).toFixed(1)},${sy(p.v).toFixed(1)}`).join(" ");
  const col = peak > 155 ? "#ef4444" : (peak > 140 ? "#f59e0b" : "#10b981");
  let svg = `<svg viewBox="0 0 ${W} ${H}"><rect x="${pl}" y="${sy(140)}" width="${W - pl - pr}" height="${Math.max(0, sy(70) - sy(140))}" fill="rgba(16,185,129,0.10)"/>`;
  svg += `<line x1="${pl}" y1="${sy(140)}" x2="${W - pr}" y2="${sy(140)}" stroke="#10b981" stroke-dasharray="4 3" opacity="0.65"/>`;
  svg += `<path d="${path}" fill="none" stroke="${col}" stroke-width="2.6"/>`;
  [0, 60, 120, 180].forEach(t => { svg += `<text x="${sx(t)}" y="${H - 6}" text-anchor="middle" fill="var(--muted)" font-size="10">${t}m</text>`; });
  [80, 110, 140].forEach(v => { svg += `<text x="${pl - 6}" y="${sy(v) + 3}" text-anchor="end" fill="var(--muted)" font-size="10">${v}</text>`; });
  svg += `</svg>`;
  document.getElementById("svgGlu").innerHTML = svg;
  document.getElementById("gluAdvice").innerHTML = peak > 140
    ? `<strong>Tip:</strong> Projected peak <strong>${Math.round(peak)} mg/dL</strong>. Adding a 20-min post-meal walk cuts ~25–32% off the spike.`
    : `<strong>Clean response:</strong> Stays comfortably inside your <strong>70–140 mg/dL</strong> optimal band.`;
}

function renderBodyBatteryAndHr() {
  const bb = LIVE.body_battery_curve || [];
  const bbWrap = document.getElementById("svgBodyBattery");
  if (!bb.length) {
    bbWrap.innerHTML = `<p style="color:var(--muted);padding:14px;margin:0;">Body Battery needs today&rsquo;s 2-second Pixel HR samples.</p>`;
  } else {
    const W = 900, H = 200, pl = 42, pr = 18, pt = 18, pb = 28;
    const sx = m => pl + (m / 1440) * (W - pl - pr);
    const sy = v => pt + (1 - v / 100) * (H - pt - pb);
    let svg = `<svg viewBox="0 0 ${W} ${H}">`;
    const hs = LIVE.hr_stats || {};
    if (hs.run_st_min != null && hs.run_en_min != null) {
      svg += `<rect x="${sx(hs.run_st_min)}" y="${pt}" width="${Math.max(8, sx(hs.run_en_min) - sx(hs.run_st_min))}" height="${H - pt - pb}" fill="rgba(56,189,248,0.16)"/>`;
      svg += `<text x="${sx((hs.run_st_min + hs.run_en_min) / 2)}" y="${pt + 12}" text-anchor="middle" fill="#38bdf8" font-size="10" font-weight="bold">RUN DRAIN</text>`;
    }
    let path = "", area = "";
    bb.forEach((p, i) => {
      const x = sx(p.min).toFixed(1), y = sy(p.bb).toFixed(1);
      path += `${i === 0 ? "M" : "L"}${x},${y} `;
      area += `${i === 0 ? "M" : "L"}${x},${y} `;
    });
    const last = bb[bb.length - 1], first = bb[0];
    area += `L${sx(last.min).toFixed(1)},${sy(0).toFixed(1)} L${sx(first.min).toFixed(1)},${sy(0).toFixed(1)} Z`;
    svg += `<path d="${area}" fill="rgba(56,189,248,0.14)"/>`;
    svg += `<path d="${path}" fill="none" stroke="#38bdf8" stroke-width="2.6"/>`;
    [25, 50, 75, 100].forEach(v => {
      svg += `<line x1="${pl}" y1="${sy(v)}" x2="${W - pr}" y2="${sy(v)}" stroke="var(--border)" stroke-dasharray="3 3"/>`;
      svg += `<text x="${pl - 6}" y="${sy(v) + 3}" text-anchor="end" fill="var(--muted)" font-size="10">${v}</text>`;
    });
    [0, 3, 6, 9, 12, 15, 18, 21, 24].forEach(h => {
      svg += `<text x="${sx(h * 60)}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="10">${String(h).padStart(2, "0")}:00</text>`;
    });
    svg += `<circle cx="${sx(last.min)}" cy="${sy(last.bb)}" r="4.5" fill="#38bdf8"/><text x="${sx(last.min) + 6}" y="${sy(last.bb) + 4}" fill="#38bdf8" font-size="11" font-weight="bold">${Math.round(last.bb)}</text>`;
    svg += `</svg>`;
    bbWrap.innerHTML = svg;
  }

  const trace = LIVE.hr_trace || [];
  const wrap = document.getElementById("svgHrTrace");
  if (!trace.length) {
    wrap.innerHTML = `<p style="color:var(--muted);padding:14px;margin:0;">No 2-second Pixel Watch HR samples synced yet for today.</p>`;
    return;
  }
  const W = 900, H = 200, pl = 42, pr = 18, pt = 18, pb = 28;
  const minY = 35, maxY = Math.max(175, Math.ceil(Math.max(...trace.map(d => d.max)) / 10) * 10);
  const sx = m => pl + (m / 1440) * (W - pl - pr);
  const sy = v => pt + (1 - (v - minY) / (maxY - minY)) * (H - pt - pb);
  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  const hs = LIVE.hr_stats || {};
  if (hs.run_st_min != null && hs.run_en_min != null) {
    svg += `<rect x="${sx(hs.run_st_min)}" y="${pt}" width="${Math.max(8, sx(hs.run_en_min) - sx(hs.run_st_min))}" height="${H - pt - pb}" fill="rgba(56,189,248,0.16)"/>`;
    svg += `<text x="${sx((hs.run_st_min + hs.run_en_min) / 2)}" y="${pt + 12}" text-anchor="middle" fill="#38bdf8" font-size="10" font-weight="bold">RUN</text>`;
  }
  let d = "";
  for (let i = 0; i < trace.length; i++) {
    const p = trace[i];
    const cmd = (i === 0 || p.min - trace[i - 1].min > 15) ? "M" : "L";
    d += `${cmd}${sx(p.min).toFixed(1)},${sy(p.avg).toFixed(1)} `;
  }
  svg += `<path d="${d}" fill="none" stroke="#10b981" stroke-width="2.2"/>`;
  [40, 60, 80, 120, 160].forEach(v => {
    if (v <= maxY) {
      svg += `<line x1="${pl}" y1="${sy(v)}" x2="${W - pr}" y2="${sy(v)}" stroke="var(--border)" stroke-dasharray="3 3"/>`;
      svg += `<text x="${pl - 6}" y="${sy(v) + 3}" text-anchor="end" fill="var(--muted)" font-size="10">${v}</text>`;
    }
  });
  [0, 3, 6, 9, 12, 15, 18, 21, 24].forEach(h => {
    svg += `<text x="${sx(h * 60)}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="10">${String(h).padStart(2, "0")}:00</text>`;
  });
  svg += `</svg>`;
  wrap.innerHTML = svg;
}

function renderRunCompare() {
  const lr = LIVE.latest_run, pr = LIVE.prev_run;
  const box = document.getElementById("runCompareBox");
  if (!lr) { box.innerHTML = `<p style="color:var(--muted);">No qualifying Garmin runs found.</p>`; return; }
  const row = (lbl, a, b) => `<tr><td style="color:var(--muted);">${lbl}</td><td><strong>${a ?? "—"}</strong></td><td>${b ?? "—"}</td></tr>`;
  box.innerHTML = `<table><thead><tr><th>Metric</th><th>Latest (${lr.date})</th><th>Prev (${pr ? pr.date : "—"})</th></tr></thead><tbody>`
    + row("Distance", lr.dist_mi + " mi", pr ? pr.dist_mi + " mi" : "—")
    + row("Avg Pace", lr.pace_str, pr ? pr.pace_str : "—")
    + row("Avg / Max HR", `${lr.avg_hr} / ${lr.max_hr ?? "—"}`, pr ? `${pr.avg_hr} / ${pr.max_hr ?? "—"}` : "—")
    + row("Aerobic Efficiency (EF)", lr.ef, pr ? pr.ef : "—")
    + row("Running Effectiveness (RE)", lr.re ?? "—", pr ? (pr.re ?? "—") : "—")
    + row("Cadence / Power", `${lr.cadence ?? "—"} spm · ${lr.power_w ?? "—"}W`, pr ? `${pr.cadence ?? "—"} spm · ${pr.power_w ?? "—"}W` : "—")
    + row("Stride / GCT", `${lr.stride_cm ?? "—"} cm · ${lr.gct_ms ?? "—"} ms`, pr ? `${pr.stride_cm ?? "—"} cm · ${pr.gct_ms ?? "—"} ms` : "—")
    + row("Vert Osc / Ratio", `${lr.vosc_cm ?? "—"} cm · ${lr.vratio_pct ?? "—"}%`, pr ? `${pr.vosc_cm ?? "—"} cm · ${pr.vratio_pct ?? "—"}%` : "—")
    + row("Zone 4+ / Load", `${lr.z4_min ?? 0}m · Load ${lr.load ?? "—"}`, pr ? `${pr.z4_min ?? 0}m · Load ${pr.load ?? "—"}` : "—")
    + `</tbody></table>`;

  const nut = LIVE.today_nutrition || {};
  const burned = lr.calories || 0;
  const remProt = Math.max(0, Math.round(115 - (nut.protein_g || 0)));
  const remKcal = Math.max(0, Math.round(2400 - (nut.kcal || 0)));
  const fuelEl = document.getElementById("fuelAdvice");
  if ((nut.kcal || 0) < 1800) {
    fuelEl.className = "warn-banner";
    fuelEl.innerHTML = `<strong>Fuel &amp; Protein Remaining:</strong> Today&rsquo;s score is <strong>${nut.score ?? 0}/100</strong> (${Math.round(nut.kcal || 0)} kcal so far vs. ~${Math.round(burned)} kcal run burn). Aim for <strong>~${remProt}g more protein</strong> &amp; <strong>~${remKcal} kcal</strong> tonight (e.g., seared salmon or seasoned chicken bowl, keeping sodium &lt;3,000 mg).`;
  } else {
    fuelEl.className = "advice-banner";
    fuelEl.innerHTML = `<strong>Solid Fueling (${nut.score ?? 0}/100):</strong> Keep dinner sodium under <strong>3,000 mg</strong> to avoid the +0.63 bpm next-morning RHR bump.`;
  }
  const mealsBox = document.getElementById("todayMealsBox");
  const items = nut.items || [];
  if (mealsBox && items.length) {
    const trs = items.map(it => `<tr><td>${it.time || "—"}</td><td>${it.meal}</td><td>${Math.round(it.kcal)}</td><td>${it.protein_g}g</td><td>${it.carbs_g}g</td><td>${it.fiber_g}g</td></tr>`).join("");
    mealsBox.innerHTML = `<details open><summary>Today&rsquo;s Logged Items (${items.length})</summary><table style="margin-top:8px;"><thead><tr><th>Time</th><th>Meal</th><th>kcal</th><th>P</th><th>C</th><th>Fiber</th></tr></thead><tbody>${trs}</tbody></table></details>`;
  }
}

function renderAcwrChart() {
  const s = (LIVE.acwr && LIVE.acwr.series) ? LIVE.acwr.series : [];
  const wrap = document.getElementById("svgAcwr");
  if (!s.length) { wrap.innerHTML = `<p style="color:var(--muted);padding:14px;">Not enough WHOOP history for 28-day ACWR.</p>`; return; }
  const W = 900, H = 220, pl = 46, pr = 48, pt = 18, pb = 28;
  const maxLoad = Math.max(16, ...s.map(d => Math.max(d.acute, d.chronic))) + 1;
  const maxRat = Math.max(1.65, ...s.map(d => d.acwr)) + 0.05;
  const sx = i => pl + (i / Math.max(1, s.length - 1)) * (W - pl - pr);
  const syL = v => pt + (1 - v / maxLoad) * (H - pt - pb);
  const syR = v => pt + (1 - (v - 0.5) / (maxRat - 0.5)) * (H - pt - pb);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  // Sweet spot ACWR 0.85 - 1.25
  svg += `<rect x="${pl}" y="${syR(1.25)}" width="${W - pl - pr}" height="${Math.max(0, syR(0.85) - syR(1.25))}" fill="rgba(16,185,129,0.10)"/>`;
  svg += `<line x1="${pl}" y1="${syR(1.4)}" x2="${W - pr}" y2="${syR(1.4)}" stroke="#ef4444" stroke-dasharray="4 3" opacity="0.6"/>`;
  const pAc = s.map((d, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${syL(d.acute).toFixed(1)}`).join(" ");
  const pCh = s.map((d, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${syL(d.chronic).toFixed(1)}`).join(" ");
  const pRat = s.map((d, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${syR(d.acwr).toFixed(1)}`).join(" ");
  svg += `<path d="${pCh}" fill="none" stroke="#818cf8" stroke-width="2.2" stroke-dasharray="5 3"/>`;
  svg += `<path d="${pAc}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>`;
  svg += `<path d="${pRat}" fill="none" stroke="#f59e0b" stroke-width="2.0"/>`;
  [0, 5, 10, 15].forEach(v => {
    if (v <= maxLoad) svg += `<text x="${pl - 6}" y="${syL(v) + 3}" text-anchor="end" fill="#38bdf8" font-size="10">${v}</text>`;
  });
  [0.85, 1.0, 1.25, 1.4].forEach(v => {
    if (v <= maxRat) svg += `<text x="${W - pr + 6}" y="${syR(v) + 3}" text-anchor="start" fill="#f59e0b" font-size="10">${v.toFixed(2)}</text>`;
  });
  for (let i = 0; i < s.length; i += Math.max(1, Math.floor(s.length / 6))) {
    svg += `<text x="${sx(i)}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="10">${s[i].date.slice(5)}</text>`;
  }
  svg += `</svg>`;
  wrap.innerHTML = svg;
}

function renderFormChart() {
  const all = LIVE.running_form_series || [];
  const metric = document.getElementById("selFormMetric").value;
  const span = document.getElementById("selFormSpan").value;
  const metaMap = {
    ef:         { lbl: "Aerobic Efficiency Factor (m/min per bpm · higher = fitter)", col: "#38bdf8", unit: "" },
    re:         { lbl: "Running Effectiveness (speed / W/kg · higher = more economical)", col: "#10b981", unit: "" },
    cadence:    { lbl: "Running Cadence (steps per minute)", col: "#818cf8", unit: " spm" },
    stride_cm:  { lbl: "Stride Length (cm)", col: "#f59e0b", unit: " cm" },
    gct_ms:     { lbl: "Ground Contact Time (ms · lower = snappier)", col: "#fb7185", unit: " ms" },
    vratio_pct: { lbl: "Vertical Ratio (% · lower = less bounce waste)", col: "#a78bfa", unit: "%" },
    power_w:    { lbl: "Running Power (Watts)", col: "#34d399", unit: " W" },
    pace_min:   { lbl: "Avg Pace (min/mi · lower = faster)", col: "#60a5fa", unit: " min/mi" },
  }[metric];

  let pts = all.filter(d => d[metric] != null);
  if (span === "recent") pts = pts.slice(-30);
  else if (span === "12m") pts = pts.filter(d => d.date >= "2025-12-01");

  const wrap = document.getElementById("svgForm");
  if (pts.length < 2) {
    wrap.innerHTML = `<p style="color:var(--muted);padding:14px;">Not enough runs with ${metaMap.lbl} in this window.</p>`;
    return;
  }
  const vals = pts.map(d => d[metric]);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const padY = (hi - lo) * 0.14 || 1;
  const minY = lo - padY, maxY = hi + padY;
  const W = 900, H = 220, pl = 52, pr = 22, pt = 20, pb = 28;
  const sx = i => pl + (i / (pts.length - 1)) * (W - pl - pr);
  const sy = v => pt + (1 - (v - minY) / (maxY - minY)) * (H - pt - pb);

  // 5-run rolling average trendline
  const roll = vals.map((_, i) => {
    const sub = vals.slice(Math.max(0, i - 4), i + 1);
    return sub.reduce((a, b) => a + b, 0) / sub.length;
  });

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let g = 0; g <= 4; g++) {
    const v = minY + (g / 4) * (maxY - minY);
    svg += `<line x1="${pl}" y1="${sy(v)}" x2="${W - pr}" y2="${sy(v)}" stroke="var(--border)" stroke-dasharray="3 3"/>`;
    svg += `<text x="${pl - 6}" y="${sy(v) + 3}" text-anchor="end" fill="var(--muted)" font-size="10">${v.toFixed(metric === "ef" || metric === "re" ? 2 : 0)}</text>`;
  }
  pts.forEach((d, i) => {
    svg += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(d[metric]).toFixed(1)}" r="3.4" fill="${metaMap.col}" opacity="0.55"><title>${d.date}: ${d[metric]}${metaMap.unit} (${d.dist_mi} mi @ ${d.pace_str})</title></circle>`;
  });
  const trPath = roll.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
  svg += `<path d="${trPath}" fill="none" stroke="${metaMap.col}" stroke-width="2.8"/>`;
  const step = Math.max(1, Math.floor(pts.length / 6));
  for (let i = 0; i < pts.length; i += step) {
    svg += `<text x="${sx(i)}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="10">${pts[i].date.slice(2, 10)}</text>`;
  }
  svg += `<text x="${pl + 6}" y="${pt + 10}" fill="var(--text)" font-size="11" font-weight="bold">${metaMap.lbl} (dots = runs · bold = 5-run avg)</text>`;
  svg += `</svg>`;
  wrap.innerHTML = svg;
}

function renderHistoricTrends() {
  const tf = document.getElementById("selTrendSpan").value;
  const metric = document.getElementById("selTrendMetric").value;
  const rows = (LIVE.trends && LIVE.trends[tf]) ? LIVE.trends[tf] : [];
  const metaMap = {
    recovery: { lbl: "WHOOP Recovery (%)", col: "#10b981", type: "line" },
    rhr:      { lbl: "Resting Heart Rate (bpm · lower = fitter)", col: "#fb7185", type: "line" },
    hrv:      { lbl: "HRV RMSSD (ms)", col: "#38bdf8", type: "line" },
    sleep_h:  { lbl: "Sleep Duration (hours)", col: "#a78bfa", type: "bar" },
    strain:   { lbl: "Average Daily WHOOP Strain", col: "#f59e0b", type: "bar" },
    run_mi:   { lbl: "Garmin Run Mileage (miles)", col: "#38bdf8", type: "bar" },
    vo2_g:    { lbl: "VO2 Max (Garmin Blue · Pixel Green)", col: "#38bdf8", type: "vo2" },
  }[metric];

  const wrap = document.getElementById("svgTrends");
  const valid = metric === "vo2_g"
    ? rows.filter(d => d.vo2_g != null || d.vo2_p != null)
    : rows.filter(d => d[metric] != null);

  if (!valid.length) {
    wrap.innerHTML = `<p style="color:var(--muted);padding:14px;">No data available for this metric/timeframe.</p>`;
  } else {
    const W = 900, H = 230, pl = 48, pr = 20, pt = 22, pb = 32;
    const vals = metric === "vo2_g"
      ? valid.flatMap(d => [d.vo2_g, d.vo2_p].filter(v => v != null))
      : valid.map(d => d[metric]);
    const lo = metaMap.type === "bar" ? 0 : Math.min(...vals);
    const hi = Math.max(...vals);
    const pad = (hi - lo) * 0.14 || 1;
    const minY = metaMap.type === "bar" ? 0 : lo - pad;
    const maxY = hi + pad;
    const sx = i => pl + ((i + 0.5) / valid.length) * (W - pl - pr);
    const sy = v => pt + (1 - (v - minY) / (maxY - minY)) * (H - pt - pb);

    let svg = `<svg viewBox="0 0 ${W} ${H}">`;
    for (let g = 0; g <= 4; g++) {
      const v = minY + (g / 4) * (maxY - minY);
      svg += `<line x1="${pl}" y1="${sy(v)}" x2="${W - pr}" y2="${sy(v)}" stroke="var(--border)" stroke-dasharray="3 3"/>`;
      svg += `<text x="${pl - 6}" y="${sy(v) + 3}" text-anchor="end" fill="var(--muted)" font-size="10">${v.toFixed(v < 10 ? 1 : 0)}</text>`;
    }

    if (metaMap.type === "bar") {
      const bw = Math.max(6, ((W - pl - pr) / valid.length) * 0.65);
      valid.forEach((d, i) => {
        const v = d[metric];
        const x = sx(i) - bw / 2;
        const y = sy(v);
        svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(1, sy(0) - y).toFixed(1)}" rx="3" fill="${metaMap.col}" opacity="0.82"><title>${d.label}: ${v}</title></rect>`;
        if (valid.length <= 12) {
          svg += `<text x="${sx(i).toFixed(1)}" y="${(y - 4).toFixed(1)}" text-anchor="middle" fill="var(--text)" font-size="10">${v}</text>`;
        }
      });
    } else if (metaMap.type === "vo2") {
      let pg = "", pp = "";
      valid.forEach((d, i) => {
        if (d.vo2_g != null) {
          pg += `${pg ? "L" : "M"}${sx(i).toFixed(1)},${sy(d.vo2_g).toFixed(1)} `;
          svg += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(d.vo2_g).toFixed(1)}" r="4" fill="#38bdf8"><title>${d.label} Garmin VO2: ${d.vo2_g}</title></circle>`;
        }
        if (d.vo2_p != null) {
          pp += `${pp ? "L" : "M"}${sx(i).toFixed(1)},${sy(d.vo2_p).toFixed(1)} `;
          svg += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(d.vo2_p).toFixed(1)}" r="4" fill="#10b981"><title>${d.label} Pixel VO2: ${d.vo2_p}</title></circle>`;
        }
      });
      if (pg) svg += `<path d="${pg}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>`;
      if (pp) svg += `<path d="${pp}" fill="none" stroke="#10b981" stroke-width="2.5"/>`;
    } else {
      const path = valid.map((d, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(d[metric]).toFixed(1)}`).join(" ");
      svg += `<path d="${path}" fill="none" stroke="${metaMap.col}" stroke-width="2.6"/>`;
      valid.forEach((d, i) => {
        svg += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(d[metric]).toFixed(1)}" r="3.6" fill="${metaMap.col}"><title>${d.label}: ${d[metric]}</title></circle>`;
      });
    }

    const step = valid.length <= 12 ? 1 : Math.ceil(valid.length / 8);
    for (let i = 0; i < valid.length; i += step) {
      svg += `<text x="${sx(i)}" y="${H - 9}" text-anchor="middle" fill="var(--muted)" font-size="10">${valid[i].label}</text>`;
    }
    svg += `<text x="${pl + 6}" y="${pt + 10}" fill="var(--text)" font-size="11" font-weight="bold">${metaMap.lbl}</text>`;
    svg += `</svg>`;
    wrap.innerHTML = svg;
  }

  // Render Annual & Recent Monthly tables
  const annBody = document.querySelector("#annualTbl tbody");
  if (annBody && !annBody.dataset.built) {
    (LIVE.trends.annual || []).slice().reverse().forEach(r => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><strong>${r.label}</strong></td><td>${r.recovery ?? "—"}%</td><td>${r.rhr ?? "—"}</td><td>${r.hrv ?? "—"}</td><td>${r.sleep_h ?? "—"}h</td><td>${r.strain ?? "—"}</td><td>${r.vo2_g ?? "—"} / ${r.vo2_p ?? "—"}</td><td><strong>${r.run_mi} mi</strong> (${r.runs})</td>`;
      annBody.appendChild(tr);
    });
    annBody.dataset.built = "1";
  }
  const moBody = document.querySelector("#monthlyTbl tbody");
  if (moBody && !moBody.dataset.built) {
    (LIVE.trends.monthly_24m || []).slice(-12).reverse().forEach(r => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><strong>${r.label}</strong></td><td>${r.recovery ?? "—"}% (${r.green_pct ?? "—"}% G)</td><td>${r.rhr ?? "—"}</td><td>${r.hrv ?? "—"}</td><td>${r.sleep_h ?? "—"}h</td><td>${r.strain ?? "—"}</td><td>${r.vo2_g ?? "—"} / ${r.vo2_p ?? "—"}</td><td>${r.run_mi} mi · ${r.active_h}h</td>`;
      moBody.appendChild(tr);
    });
    moBody.dataset.built = "1";
  }
}

function fmtMinClock(totalMin) {
  let m = ((Math.round(totalMin) % 1440) + 1440) % 1440;
  const hh24 = Math.floor(m / 60);
  const mm = m % 60;
  const ampm = hh24 < 12 ? "AM" : "PM";
  const hh12 = hh24 % 12 || 12;
  return `${hh12}:${String(mm).padStart(2, "0")} ${ampm}`;
}

function initWakeSlider() {
  const sl = document.getElementById("evWakeSlider");
  if (!sl) return;
  const sched = LIVE.sleep_schedule || { median_wake_min: 480, typical_wake_str: "8:00 AM" };
  const saved = localStorage.getItem("fitness_lab_wake_min");
  const initVal = saved ? Math.max(390, Math.min(630, parseInt(saved, 10))) : (sched.median_wake_min || 480);
  sl.value = String(initVal);
}

function resetWakeDefault() {
  localStorage.removeItem("fitness_lab_wake_min");
  const sl = document.getElementById("evWakeSlider");
  const sched = LIVE.sleep_schedule || { median_wake_min: 480 };
  if (sl) sl.value = String(sched.median_wake_min || 480);
  updateEvening();
}

function updateEvening(fromSlider) {
  const travel = document.getElementById("chkTravel").checked;
  const w = LIVE.whoop || {};
  const lr = LIVE.latest_run;
  const strain = w.strain || 10;
  const b2b = Boolean(LIVE.b2b_runs);
  const targetSleep = strain >= 14 ? (b2b ? 7.75 : 7.5) : 7.25;
  const sched = LIVE.sleep_schedule || { median_wake_min: 480, typical_wake_str: "8:00 AM", typical_bed_str: "12:15 AM" };
  const sl = document.getElementById("evWakeSlider");
  const wakeMin = sl ? parseInt(sl.value, 10) : (sched.median_wake_min || 480);
  if (fromSlider) {
    localStorage.setItem("fitness_lab_wake_min", String(wakeMin));
  }
  const wakeLbl = document.getElementById("evWakeVal");
  if (wakeLbl) wakeLbl.textContent = fmtMinClock(wakeMin);
  // Target bedtime = wake time minus sleep target minus ~20m sleep onset/brief wake buffer
  const targetBedMin = wakeMin - Math.round(targetSleep * 60) - 20;

  document.getElementById("evSleepTgt").textContent = targetSleep.toFixed(2).replace(/\.00$/, "") + " h";
  document.getElementById("evBedtime").textContent = fmtMinClock(targetBedMin);
  document.getElementById("evWake").textContent = fmtMinClock(wakeMin);
  const wakeSub = document.getElementById("evWakeSub");
  if (wakeSub) {
    wakeSub.textContent = `Your 45d typical: ${sched.typical_wake_str || "8:00 AM"}`;
  }
  document.getElementById("evSleepNote").innerHTML = travel
    ? `<strong>Travel Sleep Goal:</strong> Get daylight within 45 min of your <strong>${fmtMinClock(wakeMin)}</strong> wake-up to anchor Spain time, and aim for lights out by <strong>${fmtMinClock(targetBedMin)}</strong> for <strong>${targetSleep}h</strong> sleep (keep late Spanish dinners lighter and lower-sodium).`
    : `<strong>Causal Uplift:</strong> Based on your <strong>${fmtMinClock(wakeMin)}</strong> wake target (45d typical bed ${sched.typical_bed_str || "12:15 AM"}) after a <strong>${strain.toFixed(1)}</strong> strain day, lights out by <strong>${fmtMinClock(targetBedMin)}</strong> to hit <strong>≥${targetSleep}h</strong> with ≥80% consistency gives your largest next-day Green-recovery payoff (X-Learner Qini = 0.129).`;

  const baseRec = w.recovery || 70;
  const baseRhr = w.rhr || 40;
  const baseHrv = w.hrv || 134;
  const runToday = Boolean(lr && lr.date === LIVE.date);
  const startHr = runToday && lr.start_time.length >= 16 ? parseInt(lr.start_time.slice(11, 13), 10) : 11;
  const dRhr = (runToday ? 0.9 + Math.max(0, startHr - 10) * 0.097 : -0.3) + ((LIVE.today_nutrition && LIVE.today_nutrition.sodium_mg > 3000) ? 0.63 : 0);
  const dRec = (runToday ? -2.8 : 1.8) + (b2b ? -2.0 : 0) + (travel ? 2.8 : 0);
  const pRec = Math.max(20, Math.min(96, baseRec + dRec));
  const zone = pRec >= 67 ? "🟢 GREEN" : (pRec >= 34 ? "🟡 YELLOW" : "🔴 RED");
  document.getElementById("evPredRec").textContent = Math.round(pRec) + "%";
  document.getElementById("evPredZone").textContent = zone;
  document.getElementById("evPredRhr").textContent = (baseRhr + dRhr).toFixed(1);
  document.getElementById("evPredHrv").textContent = Math.round(baseHrv - dRhr * 2.4);
  document.getElementById("evTomorrowPlan").innerHTML = (b2b || pRec < 67)
    ? `<strong>Tomorrow Preview:</strong> Skip a 3rd straight run — take <strong>Strength (8–12 strain)</strong>, a <strong>30m Zone-2 bike spin</strong>, or <strong>Rest/Walk (&lt;8)</strong> so your legs absorb the back-to-back load.`
    : `<strong>Tomorrow Preview:</strong> Tracking for <strong>${zone}</strong> — great window for a late-morning run or bike spin (9:00–11:30 AM, your peak efficiency window).`;
}

function formatLocalTimestamps() {
  const viewerTz = (Intl.DateTimeFormat().resolvedOptions().timeZone) || LIVE.sync_tz || "UTC";
  const fmtDateTime = (iso) => {
    if (!iso) return "";
    const d = new Date(iso);
    if (isNaN(d.getTime())) return iso;
    return new Intl.DateTimeFormat(undefined, {
      month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZoneName: "short"
    }).format(d);
  };
  const fmtTime = (iso) => {
    if (!iso) return "";
    const d = new Date(iso);
    if (isNaN(d.getTime())) return iso;
    return new Intl.DateTimeFormat(undefined, {
      hour: "numeric", minute: "2-digit", timeZoneName: "short"
    }).format(d);
  };
  const snapEl = document.getElementById("pillSnapshot");
  if (snapEl && LIVE.generated_at_iso) {
    snapEl.textContent = "Snapshot: " + fmtDateTime(LIVE.generated_at_iso);
  }
  const syncEl = document.getElementById("pillSync");
  if (syncEl && LIVE.sync_times) {
    const order = ["garmin", "google_health", "whoop"];
    const parts = order
      .filter(k => LIVE.sync_times[k] && LIVE.sync_times[k].at)
      .map(k => k.toUpperCase() + ": " + fmtTime(LIVE.sync_times[k].at));
    if (parts.length) syncEl.textContent = parts.join(" · ");
  }
  const tzEl = document.getElementById("pillTz");
  if (tzEl) {
    const syncTz = LIVE.sync_tz || "America/New_York";
    tzEl.textContent = viewerTz === syncTz ? ("🌍 " + viewerTz) : ("🌍 Local: " + viewerTz + " (Sync: " + syncTz + ")");
  }
}

function initAutoTravelMode() {
  const chk = document.getElementById("chkTravel");
  if (!chk) return;
  const viewerTz = (Intl.DateTimeFormat().resolvedOptions().timeZone) || "";
  if (LIVE.auto_travel_mode || viewerTz === "Europe/Madrid" || viewerTz === "Atlantic/Canary") {
    chk.checked = true;
  }
}

initAutoTravelMode();
initWakeSlider();
formatLocalTimestamps();
populateMeals();
updateMorningAdvice();
updateWorkoutSim();
updateGlucoseSim();
updateTrainingSim();
renderBodyBatteryAndHr();
renderRunCompare();
renderAcwrChart();
renderFormChart();
renderHistoricTrends();
updateEvening();
"""


def _ring_svg(score: float, label: str, sub: str, color: str) -> str:
    pct = max(0.0, min(100.0, float(score)))
    r = 42
    circ = 2 * 3.14159 * r
    offset = circ * (1.0 - pct / 100.0)
    return f"""
    <div class="ring-card">
      <svg viewBox="0 0 108 108" class="ring-svg" aria-label="{html.escape(label)}">
        <circle cx="54" cy="54" r="{r}" fill="none" stroke="var(--ring-track)" stroke-width="9"/>
        <circle cx="54" cy="54" r="{r}" fill="none" stroke="{color}" stroke-width="9"
                stroke-linecap="round" stroke-dasharray="{circ:.1f}" stroke-dashoffset="{offset:.1f}"
                transform="rotate(-90 54 54)"/>
        <text x="54" y="57" text-anchor="middle" fill="var(--text)" font-size="24" font-weight="800">{int(round(pct))}</text>
        <text x="54" y="73" text-anchor="middle" fill="var(--muted)" font-size="9.5" font-weight="600">/ 100</text>
      </svg>
      <div class="ring-meta">
        <div class="ring-title">{html.escape(label)}</div>
        <div class="ring-sub">{html.escape(sub)}</div>
      </div>
    </div>
    """


def build_cockpit_html(
    nav_html: str,
    shared_css: str,
    generated_at: str,
    settings: Settings | None = None,
    theme_script: str = "",
) -> str:
    """Render the unified 5-tab static Daily Cockpit (Morning, Body Battery/HR, Load/Form, Trends, Evening)."""
    settings = settings or get_settings()
    meals = _load_top_meals(settings)
    illness = _load_illness_status(settings)
    live = _collect_live_cockpit_data(settings, illness)

    w = live.get("whoop") or {}
    p = live.get("pixel") or {}
    vo2 = live.get("vo2") or {}
    prox = live.get("peak_proximity") or {}
    cgm = live.get("cgm_est") or {}
    nut = live.get("today_nutrition") or {}
    hrs = live.get("hr_stats") or {}
    rd = live.get("readiness") or {}
    bb = live.get("body_battery") or {}
    acwr = live.get("acwr") or {}
    ns = live.get("night_summary") or {}
    fs = live.get("running_form_summary") or {}
    r5 = fs.get("recent5") or {}
    y26 = fs.get("y2026") or {}

    zone_cls = "ok" if w.get("zone") == "green" else ("skip" if w.get("zone") == "yellow" else "fail")
    verdict = str(rd.get("verdict", "BUILD"))
    verdict_cls = {"PUSH": "ok", "BUILD": "ok", "MAINTAIN": "skip", "CHILL": "fail"}.get(verdict, "ok")
    verdict_col = {"PUSH": "#10b981", "BUILD": "#38bdf8", "MAINTAIN": "#f59e0b", "CHILL": "#ef4444"}.get(verdict, "#38bdf8")

    sync_summary = " · ".join(
        f"{k.upper()}: {str(v.get('at', ''))[:16].replace('T', ' ')}"
        for k, v in sorted((live.get("sync_times") or {}).items())
        if k in ("whoop", "garmin", "google_health")
    ) or "Sync pending"

    default_rl_html = f"<strong>{html.escape(verdict)} — {html.escape(str(rd.get('summary', '')))}</strong> {html.escape(str(rd.get('b2b_note', '')))}"

    # Sleep stage bar percentages
    tot_sleep_stages = max(1.0, (w.get("deep_min") or 0) + (w.get("rem_min") or 0) + (w.get("light_min") or 0) + (w.get("awake_min") or 0))
    pct_deep = round((w.get("deep_min") or 0) / tot_sleep_stages * 100, 1)
    pct_rem = round((w.get("rem_min") or 0) / tot_sleep_stages * 100, 1)
    pct_light = round((w.get("light_min") or 0) / tot_sleep_stages * 100, 1)
    pct_awake = round((w.get("awake_min") or 0) / tot_sleep_stages * 100, 1)

    night_bullets_html = "".join(f"<li>{html.escape(b)}</li>" for b in (ns.get("bullets") or []))

    workout_cards_html = "".join(
        f"""
        <div class="wo-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px;">
            <span class="pill" style="font-size:0.72rem;">{html.escape(wo['rank'])}</span>
            <span class="pill ok" style="font-size:0.70rem;">{html.escape(wo['badge'])}</span>
          </div>
          <h3 style="margin:0 0 6px;font-size:1.0rem;">{html.escape(wo['title'])}</h3>
          <p style="margin:0 0 8px;font-size:0.84rem;color:var(--text);">{html.escape(wo['cue'])}</p>
          <div style="font-size:0.78rem;color:var(--green);font-weight:500;">→ {html.escape(wo['impact'])}</div>
        </div>
        """
        for wo in (live.get("suggested_workouts") or [])
    )

    payload_json = json.dumps({"live": live, "meals": meals, "illness": illness})
    script_body = (
        COCKPIT_JS_TEMPLATE
        .replace("__PAYLOAD__", payload_json)
        .replace("__DEFAULT_RL_HTML__", json.dumps(default_rl_html))
    )

    extra_css = """
.cockpit-tabs {
  display: flex; gap: 8px; overflow-x: auto; margin-bottom: 20px;
  background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 7px;
  box-shadow: var(--shadow); -webkit-overflow-scrolling: touch; scrollbar-width: thin;
}
.tab-btn {
  flex: 1 0 auto; display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  padding: 10px 16px; border-radius: 10px;
  border: 1px solid transparent; background: transparent; color: var(--muted);
  font-size: 0.88rem; font-weight: 600; cursor: pointer; white-space: nowrap; transition: all 0.16s ease;
}
.tab-btn:hover { color: var(--text); background: var(--surface-2); }
.tab-btn.active { background: var(--accent-soft); border-color: var(--accent); color: var(--text); }
.tab-pane { display: none; }
.tab-pane.active { display: block; }
.ring-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-bottom: 18px; }
.ring-card {
  display: flex; align-items: center; gap: 14px;
  background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px;
  box-shadow: var(--shadow);
}
.ring-svg { width: 84px; height: 84px; flex-shrink: 0; }
.ring-title { font-size: 0.96rem; font-weight: 700; color: var(--text); }
.ring-sub { font-size: 0.80rem; color: var(--muted); margin-top: 3px; line-height: 1.4; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(350px, 1fr)); gap: 18px; margin-bottom: 18px; }
.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; margin-bottom: 18px; }
.panel { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 18px; box-shadow: var(--shadow); }
.panel h2 { margin: 0 0 6px; font-size: 1.12rem; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.panel-sub { color: var(--muted); font-size: 0.84rem; margin: 0 0 14px; }
.wo-card { background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px; padding: 15px; }
.badge-conf { font-size: 0.67rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; padding: 3px 8px; border-radius: 999px; border: 1px solid var(--border); }
.badge-conf.high { color: var(--green); border-color: rgba(16,185,129,0.4); background: rgba(16,185,129,0.12); }
.badge-conf.med { color: var(--amber); border-color: rgba(245,158,11,0.4); background: rgba(245,158,11,0.12); }
.badge-conf.exp { color: var(--accent-2); border-color: rgba(129,140,248,0.4); background: rgba(129,140,248,0.12); }
.stage-bar { display: flex; height: 18px; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); margin: 10px 0 8px; }
.stage-legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.8rem; color: var(--muted); margin-bottom: 10px; }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }
.night-list { margin: 8px 0 0; padding-left: 18px; font-size: 0.88rem; color: var(--text); }
.night-list li { margin: 4px 0; }
.prox-row { margin-bottom: 10px; }
.prox-lbl { display: flex; justify-content: space-between; font-size: 0.83rem; margin-bottom: 4px; }
.prox-bar { height: 9px; border-radius: 999px; background: var(--surface-2); border: 1px solid var(--border); overflow: hidden; }
.prox-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #38bdf8, #10b981); }
.control { margin-bottom: 12px; }
.control label { display: flex; justify-content: space-between; font-size: 0.84rem; margin-bottom: 4px; color: var(--text); }
.val-tag { color: var(--accent); font-weight: 700; font-family: ui-monospace, monospace; }
input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
select { width: 100%; padding: 8px 10px; border-radius: 8px; background: var(--surface-2); border: 1px solid var(--border); color: var(--text); font-size: 0.88rem; }
.toggle-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 12px; }
.toggle-chip {
  display: inline-flex; align-items: center; gap: 6px; padding: 6px 11px; border-radius: 999px;
  font-size: 0.81rem; cursor: pointer; background: var(--surface-2); border: 1px solid var(--border); color: var(--text); user-select: none;
}
.result-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; margin: 12px 0; }
.metric-box { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 11px; text-align: center; }
.metric-box .mlbl { font-size: 0.69rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.metric-box .mval { font-size: 1.28rem; font-weight: 700; color: var(--text); margin-top: 3px; }
.metric-box .msub { font-size: 0.73rem; color: var(--muted); margin-top: 2px; }
.svg-wrap { background: var(--chart-bg); border: 1px solid var(--border); border-radius: 10px; padding: 10px; margin-top: 10px; overflow-x: auto; }
.svg-wrap svg { width: 100%; height: auto; display: block; min-width: 340px; }
.advice-banner { background: var(--takeaway-bg); border: 1px solid var(--takeaway-border); border-radius: 10px; padding: 12px 14px; font-size: 0.88rem; color: var(--takeaway-text); margin-top: 10px; }
.warn-banner { background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.35); border-radius: 10px; padding: 12px 14px; font-size: 0.88rem; color: var(--text); margin-top: 10px; }
.preset-row { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
.preset-btn { padding: 5px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--surface-2); color: var(--accent); font-size: 0.8rem; cursor: pointer; font-weight: 500; }
.preset-btn:hover { border-color: var(--accent); background: var(--accent-soft); }
.fresh-strip { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; font-size: 0.78rem; color: var(--muted); }
.inline-controls { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
.inline-controls select { width: auto; min-width: 210px; }
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Daily Health Cockpit — Fitness Lab</title>
  <style>{shared_css}\n{extra_css}</style>
</head>
<body>
  {nav_html}
  <main class="container">
    <section class="hero" style="padding:24px 28px;margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;">
        <div>
          <h1 style="margin:0 0 6px;font-size:1.78rem;">🎯 Fitness Lab Daily Cockpit</h1>
          <p style="margin:0;">Readiness, Body Battery, Night at a Glance, Acute/Chronic Training Load, Running Form &amp; Effectiveness, Historic Trends, and What-If Simulators — all from your real multi-wearable data.</p>
        </div>
        <label class="toggle-chip" style="border-color:rgba(245,158,11,0.45);background:rgba(245,158,11,0.12);">
          <input type="checkbox" id="chkTravel" onchange="updateEvening(); updateMorningAdvice();"> ✈️ Travel / Break Mode (Spain)
        </label>
      </div>
      <div class="fresh-strip">
        <span class="pill {zone_cls}">Date: {html.escape(str(live.get('date', 'Latest')))}</span>
        <span class="pill {verdict_cls}">Training Signal: {html.escape(verdict)}</span>
        <span class="pill ok">Illness Risk: {illness['current_risk_pct']:.1f}% ({html.escape(illness['current_alert_level'])})</span>
        <span class="pill">ACWR: {acwr.get('ratio', 1.0):.2f} ({html.escape(str(acwr.get('status', 'Sweet Spot')))})</span>
        <span class="pill" id="pillSnapshot">Snapshot: {html.escape(generated_at)}</span>
        <span class="pill" id="pillSync">{html.escape(sync_summary)} UTC</span>
        <span class="pill" id="pillTz">🌍 {html.escape(settings.timezone)}</span>
      </div>
    </section>

    <div class="cockpit-tabs" role="tablist">
      <button class="tab-btn active" data-tab="morning" onclick="switchTab('morning')">🌅 Morning</button>
      <button class="tab-btn" data-tab="intraday" onclick="switchTab('intraday')">⚡ Body Battery &amp; HR</button>
      <button class="tab-btn" data-tab="form" onclick="switchTab('form')">🏃 Load &amp; Form</button>
      <button class="tab-btn" data-tab="trends" onclick="switchTab('trends')">📊 Historic Trends</button>
      <button class="tab-btn" data-tab="evening" onclick="switchTab('evening')">🌙 Evening</button>
    </div>

    <!-- ==================== TAB 1: MORNING & READINESS ==================== -->
    <section id="tab-morning" class="tab-pane active">
      <div class="ring-grid">
        {_ring_svg(rd.get('daily_score', 74), 'Daily Readiness', f"WHOOP {w.get('recovery','—')}% · RHR {w.get('rhr','—')} · HRV {w.get('hrv','—')} ms", '#10b981')}
        {_ring_svg(rd.get('training_score', 68), f"Training Readiness · {verdict}", f"ACWR {acwr.get('ratio',1.0):.2f} · {acwr.get('status','')}", verdict_col)}
        {_ring_svg(bb.get('current', 65), 'Body Battery (Now)', f"Wake {bb.get('wake','—')} → −{bb.get('drained',0)} drained / +{bb.get('charged',0)} recharged", '#38bdf8')}
        {_ring_svg(nut.get('score', 0), 'Nutrition Score', f"Today {int(nut.get('kcal',0)):,} kcal · {nut.get('protein_g',0):.0f}g P · 7d avg {nut.get('score_7d',0):.0f}/100", '#f59e0b')}
        {_ring_svg(prox.get('overall_pct', 90), 'Peak Fitness Proximity', f"vs. Aug–Oct 2026 Peak · VO2 {vo2.get('blended_latest','—')}", '#818cf8')}
      </div>

      <div class="advice-banner" id="morningRlBanner" style="margin-bottom:18px;">{default_rl_html}</div>

      <!-- NIGHT AT A GLANCE -->
      <div class="grid-2">
        <div class="panel">
          <h2>🛏️ Night at a Glance — {html.escape(str(ns.get('headline', 'Sleep Summary')))} <span class="badge-conf high">WHOOP</span></h2>
          <p class="panel-sub">Total Sleep: <strong>{w.get('sleep_h','—')} h</strong> · Performance <strong>{w.get('sleep_performance','—')}%</strong> · Efficiency <strong>{w.get('sleep_efficiency','—')}%</strong> · Restorative <strong>{w.get('restorative_pct','—')}%</strong></p>
          <div class="stage-bar">
            <div style="width:{pct_deep}%;background:#6366f1;" title="Deep {w.get('deep_min',0)}m"></div>
            <div style="width:{pct_rem}%;background:#38bdf8;" title="REM {w.get('rem_min',0)}m"></div>
            <div style="width:{pct_light}%;background:#64748b;" title="Light {w.get('light_min',0)}m"></div>
            <div style="width:{pct_awake}%;background:#f59e0b;" title="Awake {w.get('awake_min',0)}m"></div>
          </div>
          <div class="stage-legend">
            <span><i class="dot" style="background:#6366f1;"></i>Deep: <strong>{w.get('deep_min','—')}m</strong> ({pct_deep}%)</span>
            <span><i class="dot" style="background:#38bdf8;"></i>REM: <strong>{w.get('rem_min','—')}m</strong> ({pct_rem}%)</span>
            <span><i class="dot" style="background:#64748b;"></i>Light: <strong>{w.get('light_min','—')}m</strong> ({pct_light}%)</span>
            <span><i class="dot" style="background:#f59e0b;"></i>Awake: <strong>{w.get('awake_min','—')}m</strong></span>
          </div>
          <ul class="night-list">{night_bullets_html}</ul>
        </div>

        <div class="panel">
          <h2>⌚ Blended Physiology &amp; Glucose Snapshot <span class="badge-conf med">CALIBRATED</span></h2>
          <div class="result-strip" style="margin-top:4px;">
            <div class="metric-box"><div class="mlbl">WHOOP / Pixel RHR</div><div class="mval">{w.get('rhr','—')} <span style="font-size:0.8rem;">bpm</span></div><div class="msub">Pixel {p.get('rhr','—')} (cal {p.get('rhr_cal','—')})</div></div>
            <div class="metric-box"><div class="mlbl">WHOOP / Pixel HRV</div><div class="mval">{w.get('hrv','—')} <span style="font-size:0.8rem;">ms</span></div><div class="msub">Pixel {p.get('hrv','—')} (cal {p.get('hrv_cal','—')})</div></div>
            <div class="metric-box"><div class="mlbl">Blended VO2 Max</div><div class="mval">{vo2.get('blended_latest','—')}</div><div class="msub">Garmin {vo2.get('garmin_latest','—')} · Pixel {vo2.get('pixel_latest','—')}</div></div>
            <div class="metric-box"><div class="mlbl">Est. Daily Glucose</div><div class="mval">{cgm.get('mean_mgdl',109.8)}</div><div class="msub">{int(cgm.get('band_lo',101))}–{int(cgm.get('band_hi',119))} mg/dL (Exp.)</div></div>
          </div>
          <div style="margin-top:12px;">
            <div class="prox-row"><div class="prox-lbl"><span>Running Efficiency (EF)</span><span>{html.escape(str(prox.get('ef_val','—')))} ({prox.get('ef_pct',0):.0f}%)</span></div><div class="prox-bar"><div class="prox-fill" style="width:{prox.get('ef_pct',0)}%;"></div></div></div>
            <div class="prox-row"><div class="prox-lbl"><span>Garmin VO2 Max vs. 2026 Peak</span><span>{html.escape(str(prox.get('vo2_val','—')))} ({prox.get('vo2_pct',0):.0f}%)</span></div><div class="prox-bar"><div class="prox-fill" style="width:{prox.get('vo2_pct',0)}%;"></div></div></div>
            <div class="prox-row"><div class="prox-lbl"><span>7d RHR vs. Peak (37.0 bpm)</span><span>{html.escape(str(prox.get('rhr_val','—')))} ({prox.get('rhr_pct',0):.0f}%)</span></div><div class="prox-bar"><div class="prox-fill" style="width:{prox.get('rhr_pct',0)}%;"></div></div></div>
          </div>
        </div>
      </div>

      <!-- SUGGESTED WORKOUTS -->
      <div class="panel">
        <h2>🏋️ Suggested Workouts Today (Tailored to {html.escape(verdict)} Readiness) <span class="badge-conf high">SAFE RL + CAUSAL</span></h2>
        <p class="panel-sub">Best timing window: <strong>6 AM – 12 PM</strong> (Midday #2, hard cutoff <strong>8:00 PM</strong>) · Est. LT Pace <strong>8:44/mi</strong> · VDOT 5K <strong>19:48</strong> / Half <strong>1:30:53</strong>.</p>
        <div class="grid-3" style="margin-bottom:0;">{workout_cards_html}</div>
      </div>

      <!-- INTERACTIVE SIMULATORS -->
      <div class="grid-2">
        <div class="panel">
          <h2>⚡ What-If Workout &amp; Timing Simulator <span class="badge-conf high">CAUSAL + TIMING</span></h2>
          <p class="panel-sub">Test modality, start hour (6 AM–9 PM), sleep, sodium, and stressors to preview tomorrow&rsquo;s recovery.</p>
          <div class="control">
            <label>Planned Workout</label>
            <select id="simSport" onchange="updateWorkoutSim()">
              <option value="rest">Rest / Easy Mobility (&lt;8 strain)</option>
              <option value="walk">Long Walk / Sightseeing (60 min)</option>
              <option value="strength" selected>Strength Training (45 min, +1.75% Rec)</option>
              <option value="cycle">Cycling Spin (45 min, +1.0% EF bridge)</option>
              <option value="run_easy">Easy Aerobic Run (40 min, Z2/Z3)</option>
              <option value="run_hard">Hard / Threshold Run (50 min, Z4+)</option>
            </select>
          </div>
          <div class="control"><label>Workout Start Time <span class="val-tag" id="lblStartHr">10:00 AM</span></label><input type="range" id="slStartHr" min="6" max="21" step="0.5" value="10" oninput="updateWorkoutSim()"></div>
          <div class="control"><label>Tonight&rsquo;s Sleep (hrs) <span class="val-tag" id="lblSimSleep">7.5 h</span></label><input type="range" id="slSimSleep" min="5.5" max="9.5" step="0.25" value="7.5" oninput="updateWorkoutSim()"></div>
          <div class="control"><label>Daily Sodium (mg) <span class="val-tag" id="lblSimSod">2,200 mg</span></label><input type="range" id="slSimSod" min="1000" max="5000" step="100" value="2200" oninput="updateWorkoutSim()"></div>
          <div class="toggle-row">
            <label class="toggle-chip"><input type="checkbox" id="chkSimSocial" onchange="updateWorkoutSim()"> Family/Friends (+3.8%)</label>
            <label class="toggle-chip"><input type="checkbox" id="chkSimVideo" onchange="updateWorkoutSim()"> Video Calls (−4.3%)</label>
            <label class="toggle-chip"><input type="checkbox" id="chkSimWfh" onchange="updateWorkoutSim()"> WFH (−4.4%)</label>
          </div>
          <div class="result-strip">
            <div class="metric-box"><div class="mlbl">Tomorrow Rec</div><div class="mval" id="simOutRec">—</div><div class="msub" id="simOutZone">—</div></div>
            <div class="metric-box"><div class="mlbl">ΔRHR Overnight</div><div class="mval" id="simOutRhr">—</div><div class="msub" id="simOutRhrAbs">—</div></div>
            <div class="metric-box"><div class="mlbl">ΔHRV Overnight</div><div class="mval" id="simOutHrv">—</div><div class="msub">Timing + Mode</div></div>
            <div class="metric-box"><div class="mlbl">Est. Deep+REM</div><div class="mval" id="simOutSleepStage">—</div><div class="msub">vs 241.5m avg</div></div>
          </div>
          <div class="advice-banner" id="simWorkoutAdvice"></div>
        </div>

        <div class="panel">
          <h2>🥗 Meal Playbook &amp; CGM Spike Simulator <span class="badge-conf med">STELO + MACROS</span></h2>
          <p class="panel-sub">Load a top-scored real meal or customize carbs to preview your 3-hour post-meal glucose curve.</p>
          <div class="control"><label>Top Real Logged Meal</label><select id="selMealPreset" onchange="applyMealPreset()"><option value="">— Custom Meal —</option></select></div>
          <div class="control">
            <label>Food Category (Your Sensitivity)</label>
            <select id="selFood" onchange="updateGlucoseSim()">
              <option value="rice">Rice &amp; Noodles / Pasta (+18.2 mg/dL excess)</option>
              <option value="liquid">Liquid Sugar / Juice (+8.8 mg/dL excess)</option>
              <option value="bread">Bread / Toast / Pizza / Paella (+6.3 excess)</option>
              <option value="fruit">Fruit / Yogurt / Oats (+3.8 excess)</option>
              <option value="protein" selected>Chicken / Salmon / Eggs / Veg (Balanced)</option>
              <option value="buffered">Nuts / Trail Mix / Dark Choc (−6.0 buffered)</option>
            </select>
          </div>
          <div class="control"><label>Carbs (g) <span class="val-tag" id="lblCarbs">55 g</span></label><input type="range" id="slCarbs" min="10" max="150" step="5" value="55" oninput="updateGlucoseSim()"></div>
          <div class="toggle-row">
            <label class="toggle-chip"><input type="checkbox" id="chkWalk" onchange="updateGlucoseSim()"> 20-Min Post-Meal Walk</label>
            <label class="toggle-chip"><input type="checkbox" id="chkProtBuf" checked onchange="updateGlucoseSim()"> +30g Protein/Fiber Preload</label>
          </div>
          <div class="result-strip">
            <div class="metric-box"><div class="mlbl">Peak Glucose</div><div class="mval" id="outPeakBg">—</div><div class="msub" id="outDeltaBg">—</div></div>
            <div class="metric-box"><div class="mlbl">2h Post-Meal</div><div class="mval" id="out2hBg">—</div><div class="msub">Target &lt;140</div></div>
            <div class="metric-box"><div class="mlbl">Band</div><div class="mval" id="outBgBand">—</div><div class="msub">70–140 Optimal</div></div>
          </div>
          <div class="svg-wrap" id="svgGlu"></div>
          <div class="advice-banner" id="gluAdvice"></div>
        </div>
      </div>

      <div class="panel">
        <h2>📈 Weekly Training Budget → VO2 Max &amp; Race Potential <span class="badge-conf med">BAYESIAN MMM</span></h2>
        <div class="preset-row">
          <button class="preset-btn" onclick="applyTrainPreset(1.7, 1.35, 0.41, 1.62)">Actual 2026 Mix</button>
          <button class="preset-btn" onclick="applyTrainPreset(3.7, 2.3, 0.0, 0.0)">Bayesian 6h VO2 Opt</button>
          <button class="preset-btn" onclick="applyTrainPreset(3.2, 2.0, 1.2, 1.5)">Balanced Hybrid Pro</button>
          <button class="preset-btn" onclick="applyTrainPreset(1.2, 4.5, 0.8, 1.0)">Spain Trip Maintenance</button>
        </div>
        <div class="grid-2" style="margin-bottom:0;">
          <div>
            <div class="control"><label>Running (hrs/wk) <span class="val-tag" id="lblRun">3.2 h</span></label><input type="range" id="slRun" min="0" max="7" step="0.1" value="3.2" oninput="updateTrainingSim()"></div>
            <div class="control"><label>Walking (hrs/wk) <span class="val-tag" id="lblWalk">2.0 h</span></label><input type="range" id="slWalk" min="0" max="7" step="0.1" value="2.0" oninput="updateTrainingSim()"></div>
            <div class="control"><label>Cycling (hrs/wk) <span class="val-tag" id="lblCycle">1.2 h</span></label><input type="range" id="slCycle" min="0" max="6" step="0.1" value="1.2" oninput="updateTrainingSim()"></div>
            <div class="control"><label>Strength (hrs/wk) <span class="val-tag" id="lblStr">1.5 h</span></label><input type="range" id="slStr" min="0" max="5" step="0.1" value="1.5" oninput="updateTrainingSim()"></div>
          </div>
          <div>
            <div class="result-strip" style="margin-top:0;">
              <div class="metric-box"><div class="mlbl">Projected VO2</div><div class="mval" id="outVo2">—</div><div class="msub" id="outVo2Sub">—</div></div>
              <div class="metric-box"><div class="mlbl">5K Potential</div><div class="mval" id="out5k">—</div><div class="msub" id="out5kPace">—</div></div>
              <div class="metric-box"><div class="mlbl">Half Marathon</div><div class="mval" id="outHalf">—</div><div class="msub" id="outHalfPace">—</div></div>
              <div class="metric-box"><div class="mlbl">Marathon</div><div class="mval" id="outMara">—</div><div class="msub" id="outCadence">—</div></div>
            </div>
            <div class="advice-banner" id="trainAdvice"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 2: BODY BATTERY & INTRADAY HR ==================== -->
    <section id="tab-intraday" class="tab-pane">
      <div class="panel">
        <h2>⚡ Estimated Body Battery Throughout Today (0–100) <span class="badge-conf med">MODELED FROM 2s HR + SLEEP</span></h2>
        <p class="panel-sub">Starts at morning wake charge ({bb.get('wake','—')}/100 around {html.escape(str(bb.get('wake_label','06:30')))}), drains proportionally with elevated HR/workouts (−{bb.get('drained',0)}), and recharges during deep parasympathetic rest (+{bb.get('charged',0)}).</p>
        <div class="result-strip">
          <div class="metric-box"><div class="mlbl">Morning Wake</div><div class="mval">{bb.get('wake','—')}</div><div class="msub">Recovery + Sleep</div></div>
          <div class="metric-box"><div class="mlbl">Current Battery</div><div class="mval" style="color:var(--accent);">{bb.get('current','—')}</div><div class="msub">Latest sample</div></div>
          <div class="metric-box"><div class="mlbl">Total Drained</div><div class="mval">−{bb.get('drained',0)}</div><div class="msub">Workout + stress</div></div>
          <div class="metric-box"><div class="mlbl">Day Low</div><div class="mval">{bb.get('min_val','—')}</div><div class="msub">Floor today</div></div>
        </div>
        <div class="svg-wrap" id="svgBodyBattery"></div>
      </div>

      <div class="panel">
        <h2>💓 Today&rsquo;s Pixel Watch 2-Second Heart Rate Curve <span class="badge-conf high">HIGH</span></h2>
        <p class="panel-sub">5-minute trace from {hrs.get('samples',0):,} samples ({html.escape(str(hrs.get('start_ts','—')))}–{html.escape(str(hrs.get('end_ts','—')))} local time).</p>
        <div class="result-strip">
          <div class="metric-box"><div class="mlbl">Overnight (1–6a)</div><div class="mval">{hrs.get('overnight_avg','—')}</div><div class="msub">Quiet sleep bpm</div></div>
          <div class="metric-box"><div class="mlbl">Pre-Run Awake</div><div class="mval">{hrs.get('pre_awake_avg','—')}</div><div class="msub">9–11 AM bpm</div></div>
          <div class="metric-box"><div class="mlbl">Run Avg (Pixel)</div><div class="mval">{hrs.get('run_pixel_avg','—')}</div><div class="msub">Garmin/WHOOP match</div></div>
          <div class="metric-box"><div class="mlbl">Cardiac Drift</div><div class="mval">{f"{hrs['drift_bpm']:+.1f}" if hrs.get('drift_bpm') is not None else '—'}</div><div class="msub">{f"{hrs['drift_pct']:+.1f}% (1st→2nd)" if hrs.get('drift_pct') is not None else 'No run today'}</div></div>
          <div class="metric-box"><div class="mlbl">3–5 PM Baseline</div><div class="mval">{hrs.get('post_3pm_avg','—')}</div><div class="msub">Post-run recovery</div></div>
        </div>
        <div class="svg-wrap" id="svgHrTrace"></div>
      </div>

      <div class="grid-2">
        <div class="panel">
          <h2>🏃 Latest Run vs. Previous Run <span class="badge-conf high">GARMIN</span></h2>
          <div id="runCompareBox" style="overflow-x:auto;"></div>
        </div>
        <div class="panel">
          <h2>🥗 Nutrition Summary &amp; Score <span class="badge-conf high">TODAY {nut.get('score',0)}/100 · 7D {nut.get('score_7d',0):.0f}/100</span></h2>
          <p class="panel-sub">Scored on Protein (30), Fiber (25), Fueling Balance (20), and Sodium/Sugar Moderation (25). 7-day clean avg: <strong>{int(nut.get('avg7_kcal',0)):,} kcal · {nut.get('avg7_protein_g',0):.0f}g P · {nut.get('avg7_fiber_g',0):.0f}g fiber</strong>.</p>
          <div class="result-strip">
            <div class="metric-box"><div class="mlbl">Logged kcal</div><div class="mval">{int(nut.get('kcal',0)):,}</div><div class="msub">{nut.get('entries',0)} items today</div></div>
            <div class="metric-box"><div class="mlbl">Protein</div><div class="mval">{nut.get('protein_g',0):.0f}g</div><div class="msub">Target 110–130g</div></div>
            <div class="metric-box"><div class="mlbl">Carbs / Fat</div><div class="mval" style="font-size:1.05rem;">{nut.get('carbs_g',0):.0f}g / {nut.get('fat_g',0):.0f}g</div><div class="msub">Sugar {nut.get('sugar_g',0):.0f}g</div></div>
            <div class="metric-box"><div class="mlbl">Fiber / Sodium</div><div class="mval" style="font-size:1.05rem;">{nut.get('fiber_g',0):.0f}g · {int(nut.get('sodium_mg',0)):,}mg</div><div class="msub">Goal ≥28g / &lt;3,000mg</div></div>
          </div>
          <div style="margin:10px 0;">
            <div class="prox-row"><div class="prox-lbl"><span>Protein Target (110g)</span><span>{nut.get('protein_g',0):.0f} / 110g ({min(100, round(nut.get('protein_g',0)/110*100))}%)</span></div><div class="prox-bar"><div class="prox-fill" style="width:{min(100, round(nut.get('protein_g',0)/110*100))}%;"></div></div></div>
            <div class="prox-row"><div class="prox-lbl"><span>Fiber Target (28g)</span><span>{nut.get('fiber_g',0):.0f} / 28g ({min(100, round(nut.get('fiber_g',0)/28*100))}%)</span></div><div class="prox-bar"><div class="prox-fill" style="width:{min(100, round(nut.get('fiber_g',0)/28*100))}%;"></div></div></div>
            <div class="prox-row"><div class="prox-lbl"><span>Calories vs. ~2,400 kcal Base</span><span>{int(nut.get('kcal',0)):,} / 2,400 kcal ({min(100, round(nut.get('kcal',0)/2400*100))}%)</span></div><div class="prox-bar"><div class="prox-fill" style="width:{min(100, round(nut.get('kcal',0)/2400*100))}%;"></div></div></div>
          </div>
          <div class="advice-banner" id="fuelAdvice"></div>
          <div id="todayMealsBox" style="margin-top:12px;overflow-x:auto;"></div>
          <p class="panel-sub" style="margin:10px 0 0;">Today&rsquo;s steps (Pixel Watch): <strong>{p.get('steps',0):,}</strong> · WHOOP Day Strain: <strong>{w.get('strain',0):.1f}</strong> / 21</p>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 3: LOAD & RUNNING FORM ==================== -->
    <section id="tab-form" class="tab-pane">
      <div class="panel">
        <h2>⚖️ Acute (7d) vs. Chronic (28d) Training Load &amp; ACWR <span class="badge-conf high">60-DAY LOAD</span></h2>
        <p class="panel-sub">Blue = 7d Acute Strain · Dashed Indigo = 28d Chronic Baseline · Amber = ACWR Ratio (Green band = 0.85–1.25 sweet spot; red dashed = 1.4 overload alert).</p>
        <div class="result-strip">
          <div class="metric-box"><div class="mlbl">Acute Load (7d)</div><div class="mval" style="color:#38bdf8;">{acwr.get('acute_7d',0):.2f}</div><div class="msub">Avg daily strain</div></div>
          <div class="metric-box"><div class="mlbl">Chronic Load (28d)</div><div class="mval" style="color:#818cf8;">{acwr.get('chronic_28d',0):.2f}</div><div class="msub">Fitness base</div></div>
          <div class="metric-box"><div class="mlbl">ACWR Ratio</div><div class="mval" style="color:#f59e0b;">{acwr.get('ratio',1.0):.2f}</div><div class="msub">Sweet spot 0.85–1.25</div></div>
          <div class="metric-box"><div class="mlbl">Load Status</div><div class="mval" style="font-size:1.0rem;">{html.escape(str(acwr.get('status','Sweet Spot')))}</div><div class="msub">Injury guardrail</div></div>
        </div>
        <div class="svg-wrap" id="svgAcwr"></div>
      </div>

      <div class="panel">
        <h2>👟 Garmin Running Performance, Form &amp; Effectiveness Over Time <span class="badge-conf high">{fs.get('n_total',0)} RUNS</span></h2>
        <p class="panel-sub">Interactive chart across your Garmin running history ({fs.get('n_form',0)} runs with full biomechanics: GCT, Stride, Vertical Osc/Ratio, Power &amp; Running Effectiveness). Hover any dot for exact run details.</p>
        <div class="inline-controls">
          <select id="selFormMetric" onchange="renderFormChart()">
            <option value="ef" selected>Aerobic Efficiency Factor (EF · m/min per bpm)</option>
            <option value="re">Running Effectiveness (RE · speed / W/kg)</option>
            <option value="cadence">Cadence (spm)</option>
            <option value="stride_cm">Stride Length (cm)</option>
            <option value="gct_ms">Ground Contact Time (ms)</option>
            <option value="vratio_pct">Vertical Ratio (%)</option>
            <option value="power_w">Running Power (Watts)</option>
            <option value="pace_min">Avg Pace (min/mi)</option>
          </select>
          <select id="selFormSpan" onchange="renderFormChart()">
            <option value="recent">Last 30 Runs</option>
            <option value="12m" selected>Last ~12 Months</option>
            <option value="all">Last 180 Runs (Multi-Year)</option>
          </select>
        </div>
        <div class="svg-wrap" id="svgForm"></div>

        <h3 style="margin:18px 0 8px;font-size:1.0rem;">Running Form &amp; Effectiveness Scorecard (Recent 5 Runs vs. 2026 Avg)</h3>
        <div style="overflow-x:auto;">
          <table>
            <thead><tr><th>Metric</th><th>Last 5 Runs</th><th>2026 Avg</th><th>Target / Interpretation</th></tr></thead>
            <tbody>
              <tr><td><strong>Aerobic Efficiency (EF)</strong></td><td><strong>{r5.get('ef','—')}</strong></td><td>{y26.get('ef','—')}</td><td>Higher = faster per heartbeat (2026 Peak: 1.130)</td></tr>
              <tr><td><strong>Running Effectiveness (RE)</strong></td><td><strong>{r5.get('re','—')}</strong></td><td>{y26.get('re','—')}</td><td>Higher = more forward speed per W/kg (~0.90–1.05 typical)</td></tr>
              <tr><td><strong>Avg Pace</strong></td><td><strong>{html.escape(str(r5.get('pace_str','—')))}</strong></td><td>{html.escape(str(y26.get('pace_str','—')))}</td><td>Recent 5 runs are faster than 2026 average</td></tr>
              <tr><td><strong>Cadence</strong></td><td><strong>{r5.get('cadence','—')} spm</strong></td><td>{y26.get('cadence','—')} spm</td><td>Higher reduces braking force (cycling adds +1.69 spm)</td></tr>
              <tr><td><strong>Stride Length</strong></td><td><strong>{r5.get('stride_cm','—')} cm</strong></td><td>{y26.get('stride_cm','—')} cm</td><td>Drops ~7–9 cm on sore/heavy legs (great fatigue tell)</td></tr>
              <tr><td><strong>Ground Contact Time (GCT)</strong></td><td><strong>{r5.get('gct_ms','—')} ms</strong></td><td>{y26.get('gct_ms','—')} ms</td><td>Lower = snappier spring stiffness (&lt;270 ms strong)</td></tr>
              <tr><td><strong>Vertical Osc / Ratio</strong></td><td><strong>{r5.get('vosc_cm','—')} cm · {r5.get('vratio_pct','—')}%</strong></td><td>{y26.get('vosc_cm','—')} cm · {y26.get('vratio_pct','—')}%</td><td>Lower Vertical Ratio (&lt;8.5%) = efficient forward drive</td></tr>
              <tr><td><strong>Running Power</strong></td><td><strong>{r5.get('power_w','—')} W</strong></td><td>{y26.get('power_w','—')} W</td><td>Tracks mechanical output independent of hills/wind</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 4: HISTORIC TRENDS ==================== -->
    <section id="tab-trends" class="tab-pane">
      <div class="panel">
        <h2>📊 Historic Trends Explorer (30-Day · Month-by-Month · Annual) <span class="badge-conf high">2020–2026</span></h2>
        <p class="panel-sub">Switch between daily 30-day movement, 24-month trajectory, and multi-year annual progression across every core biometric.</p>
        <div class="inline-controls">
          <select id="selTrendSpan" onchange="renderHistoricTrends()">
            <option value="daily_30d" selected>Last 30 Days (Daily)</option>
            <option value="monthly_24m">Month-by-Month (Last 24 Months)</option>
            <option value="annual">Annual Summary (2020–2026)</option>
          </select>
          <select id="selTrendMetric" onchange="renderHistoricTrends()">
            <option value="recovery" selected>WHOOP Recovery (%)</option>
            <option value="rhr">Resting Heart Rate (bpm)</option>
            <option value="hrv">HRV RMSSD (ms)</option>
            <option value="sleep_h">Sleep Duration (hours)</option>
            <option value="strain">Daily WHOOP Strain</option>
            <option value="run_mi">Garmin Run Mileage (mi)</option>
            <option value="vo2_g">VO2 Max (Garmin + Pixel)</option>
          </select>
        </div>
        <div class="svg-wrap" id="svgTrends"></div>
      </div>

      <div class="grid-2">
        <div class="panel">
          <h2>📅 Annual Progression (2020–2026)</h2>
          <div style="overflow-x:auto;">
            <table id="annualTbl">
              <thead><tr><th>Year</th><th>Rec</th><th>RHR</th><th>HRV</th><th>Sleep</th><th>Strain</th><th>VO2 (G/P)</th><th>Run Miles</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
        <div class="panel">
          <h2>🗓️ Month-by-Month (Last 12 Months)</h2>
          <div style="overflow-x:auto;">
            <table id="monthlyTbl">
              <thead><tr><th>Month</th><th>Recovery</th><th>RHR</th><th>HRV</th><th>Sleep</th><th>Strain</th><th>VO2 (G/P)</th><th>Volume</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 5: EVENING & TOMORROW ==================== -->
    <section id="tab-evening" class="tab-pane">
      <div class="grid-2">
        <div class="panel">
          <h2>🌙 Tonight&rsquo;s Bedtime &amp; Sleep Target <span class="badge-conf high">CAUSAL UPLIFT</span></h2>
          <p class="panel-sub">Personalized to your actual 45-day WHOOP wake schedule, today&rsquo;s strain ({w.get('strain',0):.1f}), and your ≥80% Sleep Consistency causal gain (+7.4 min sleep).</p>
          <div class="control" style="margin-bottom:14px;">
            <label>
              <span>⏰ Preferred Wake Time <button type="button" class="preset-btn" style="padding:2px 8px;font-size:0.72rem;margin-left:6px;" onclick="resetWakeDefault()">Reset to 45d avg</button></span>
              <span class="val-tag" id="evWakeVal">{html.escape(str((live.get('sleep_schedule') or {}).get('typical_wake_str', '8:00 AM')))}</span>
            </label>
            <input type="range" id="evWakeSlider" min="390" max="630" step="15" value="{int((live.get('sleep_schedule') or {}).get('median_wake_min', 480))}" oninput="updateEvening(true)">
            <div style="display:flex;justify-content:space-between;font-size:0.72rem;color:var(--muted);margin-top:2px;">
              <span>6:30 AM</span><span>8:00 AM</span><span>9:30 AM</span><span>10:30 AM</span>
            </div>
          </div>
          <div class="result-strip">
            <div class="metric-box"><div class="mlbl">Target Bedtime</div><div class="mval" id="evBedtime">{html.escape(str((live.get('sleep_schedule') or {}).get('typical_bed_str', '12:15 AM')))}</div><div class="msub">Includes ~20m wind-down</div></div>
            <div class="metric-box"><div class="mlbl">Sleep Target</div><div class="mval" id="evSleepTgt">7.5 h</div><div class="msub">vs 7.05h avg</div></div>
            <div class="metric-box"><div class="mlbl">Projected Wake</div><div class="mval" id="evWake">{html.escape(str((live.get('sleep_schedule') or {}).get('typical_wake_str', '8:00 AM')))}</div><div class="msub" id="evWakeSub">Your 45d typical</div></div>
          </div>
          <div class="advice-banner" id="evSleepNote"></div>
        </div>

        <div class="panel">
          <h2>🔮 Predicted Tomorrow Morning <span class="badge-conf med">MEDIUM</span></h2>
          <p class="panel-sub">Combines today&rsquo;s actual strain, run start hour, logged sodium, and baseline WHOOP recovery.</p>
          <div class="result-strip">
            <div class="metric-box"><div class="mlbl">Pred. Recovery</div><div class="mval" id="evPredRec">—</div><div class="msub" id="evPredZone">—</div></div>
            <div class="metric-box"><div class="mlbl">Pred. RHR</div><div class="mval" id="evPredRhr">—</div><div class="msub">Today: {w.get('rhr','—')} bpm</div></div>
            <div class="metric-box"><div class="mlbl">Pred. HRV</div><div class="mval" id="evPredHrv">—</div><div class="msub">Today: {w.get('hrv','—')} ms</div></div>
          </div>
          <div class="advice-banner" id="evTomorrowPlan"></div>
        </div>
      </div>

      <div class="panel">
        <h2>✈️ Break / Travel Preservation Playbook (Spain Dec 26 – Jan 9) <span class="badge-conf high">n=63 BREAKS</span></h2>
        <p class="panel-sub">Verified ranking of what best preserves your running efficiency (ΔEF) during 5–45 day breaks:</p>
        <div class="grid-3" style="margin-bottom:14px;">
          <div class="metric-box" style="text-align:left;">
            <div class="mlbl" style="color:var(--green);">🥇 #1 Cycling Cross-Training</div>
            <div class="mval" style="font-size:1.1rem;">+0.0103 EF / h/wk</div>
            <div class="msub">p = 0.031 (controlled) · 25–35m hotel bike 1–2×/wk protects your running engine best</div>
          </div>
          <div class="metric-box" style="text-align:left;">
            <div class="mlbl" style="color:var(--accent);">🥈 #2 Strength &amp; Short Runs</div>
            <div class="mval" style="font-size:1.1rem;">r = +0.275 (p = 0.029)</div>
            <div class="msub">2 short lifts/wk + 1–2 easy 25–35m late-morning runs top up your 8.2-wk carryover</div>
          </div>
          <div class="metric-box" style="text-align:left;">
            <div class="mlbl" style="color:var(--amber);">🚶 Sightseeing Walking</div>
            <div class="mval" style="font-size:1.1rem;">12k–20k steps/day</div>
            <div class="msub">Great glucose/HRV base &amp; post-paella paseo — pair w/ bike or short run for cardio</div>
          </div>
        </div>
        <div class="advice-banner" style="margin-top:0;">
          <strong>✈️ Your Personal Travel &amp; Damage-Control Curve (7 Trips incl. Apr 2024 Spain):</strong>
          <strong>Days 0–1 (Dec 26–27):</strong> Sharp red-eye dip (avg 29% rec, 3.3h sleep) → walk &amp; sunlight only, no hard strain. ·
          <strong>Days +2 to +13 (Dec 28–Jan 8):</strong> Fast rebound to <strong>~80% Green</strong> &amp; <strong>+3.7 ms HRV</strong> (Vacation boost <strong>+6.0% rec</strong>, p=0.0004).
          <strong>🍷 Spain Wine Rule:</strong> Never stack alcohol + late dinner (drops recovery <strong>69.0% → 55.7%</strong>, −13.2% p=0.001, −10.4 ms HRV!) — finish tapas earlier &amp; hydrate.
          <strong>🏃 Aerobic Zone Cue:</strong> At ~15 mi/wk, steady <strong>148–158 bpm</strong> (Garmin Z3 / true Karvonen aerobic) is your #1 forward VO2 builder (+0.137/hr, p&lt;0.001) with zero extra RHR tax vs Z2; save strict Z2 (&lt;150 bpm) &amp; cap Z4–Z5 ≤10–14% when ramping to 25–35+ mi/wk. ·
          <strong>Return Home (Jan 10–14):</strong> Guard against your delayed post-trip slump (55–63% rec) — ease back in with 3–4 light days.
          (<a href="causal_inference.html#run_travel_impact">Travel Study</a> · <a href="causal_inference.html#run_alcohol_caffeine_playbook">Alcohol Playbook</a> · <a href="physiology_nutrition.html#run_training_zone_distribution">Zone Audit</a>)
        </div>
      </div>
    </section>

    <footer class="footer">
      Powered by <code>fitness-health report</code> · Explore all 75 research modules in <a href="index.html">Overview</a> &amp; <a href="guide.html">Plain-English Guide</a>.
    </footer>
  </main>

  <script>
{script_body}
  </script>
  {theme_script}
</body>
</html>
"""
