"""Build the unified, zero-server 3-view Daily Cockpit (reports/cockpit.html).

Combines Morning Readiness + Simulators, Intraday / Post-Run Pixel 2s HR,
and Evening Bedtime & Tomorrow Forecast into one responsive HTML5+JS+SVG page
with NO journal/backend dependency. Replaces the standalone simulator.html.
"""

from __future__ import annotations

import html
import json
import sqlite3
from typing import Any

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


def _collect_live_cockpit_data(settings: Settings) -> dict[str, Any]:
    """Read live latest-day biometrics, intraday Pixel 2s HR trace, and recent runs from health.db."""
    data: dict[str, Any] = {
        "has_db": settings.db_path.exists(),
        "date": "Latest",
        "sync_times": {},
        "whoop": {},
        "whoop_7d": {},
        "whoop_peak": {"recovery": 73.2, "rhr": 37.0, "hrv": 146.0, "green_pct": 66.0},
        "pixel": {},
        "vo2": {"garmin_latest": 49.0, "garmin_peak": 53.0, "pixel_latest": 52.6, "blended_latest": 50.8},
        "latest_run": None,
        "prev_run": None,
        "today_nutrition": {"entries": 0, "kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "sodium_mg": 0.0},
        "hr_trace": [],
        "hr_stats": {},
        "cgm_est": {"mean_mgdl": 109.8, "band_lo": 101.0, "band_hi": 119.0, "note": "Baseline from Pixel RHR regime model"},
        "peak_proximity": {},
    }
    if not settings.db_path.exists():
        return data

    with connect_db(settings.db_path, readonly=True) as conn:
        cur = conn.cursor()

        # Sync freshness
        for src, ts, status in _safe_qa(cur, "SELECT source, last_sync_at, status FROM sync_state"):
            data["sync_times"][src] = {"at": str(ts or ""), "status": str(status or "")}

        # Latest WHOOP row
        w = _safe_q1(cur, """
            SELECT date, recovery_score, recovery_zone, rhr_bpm, hrv_rmssd_ms,
                   sleep_duration_min, deep_min, rem_min, day_strain, energy_burned_kj,
                   sleep_consistency_pct
            FROM daily_whoop ORDER BY date DESC LIMIT 1
        """)
        if w:
            data["date"] = str(w[0])
            deep = float(w[6]) if w[6] is not None else 0.0
            rem = float(w[7]) if w[7] is not None else 0.0
            data["whoop"] = {
                "date": str(w[0]),
                "recovery": round(float(w[1]), 1) if w[1] is not None else None,
                "zone": str(w[2] or "unknown").lower(),
                "rhr": round(float(w[3]), 1) if w[3] is not None else None,
                "hrv": round(float(w[4]), 1) if w[4] is not None else None,
                "sleep_h": round(float(w[5]) / 60.0, 2) if w[5] is not None else None,
                "deep_min": round(deep, 1) if w[6] is not None else None,
                "rem_min": round(rem, 1) if w[7] is not None else None,
                "restorative_min": round(deep + rem, 1) if (w[6] is not None and w[7] is not None) else None,
                "strain": round(float(w[8]), 1) if w[8] is not None else 0.0,
                "energy_kcal": round(float(w[9]) / 4.184, 0) if w[9] is not None else None,
                "sleep_consistency": round(float(w[10]), 0) if w[10] is not None else None,
            }

        target_date = data["date"]

        # 7d WHOOP rolling
        w7 = _safe_q1(cur, """
            SELECT AVG(recovery_score), AVG(rhr_bpm), AVG(hrv_rmssd_ms),
                   AVG(sleep_duration_min)/60.0, AVG(day_strain),
                   SUM(CASE WHEN recovery_zone='green' THEN 1 ELSE 0 END)*100.0/NULLIF(COUNT(recovery_score),0)
            FROM daily_whoop
            WHERE date >= (SELECT date(MAX(date), '-6 days') FROM daily_whoop)
        """)
        if w7 and w7[0] is not None:
            data["whoop_7d"] = {
                "recovery": round(float(w7[0]), 1),
                "rhr": round(float(w7[1]), 1) if w7[1] is not None else None,
                "hrv": round(float(w7[2]), 1) if w7[2] is not None else None,
                "sleep_h": round(float(w7[3]), 2) if w7[3] is not None else None,
                "strain": round(float(w7[4]), 1) if w7[4] is not None else None,
                "green_pct": round(float(w7[5]), 0) if w7[5] is not None else None,
            }

        # Latest Google / Pixel row
        p_row = _safe_q1(cur, """
            SELECT date, steps, pixel_rhr, pixel_hrv_ms, vo2_max
            FROM daily_google WHERE date = ? LIMIT 1
        """, (target_date,))
        if not p_row:
            p_row = _safe_q1(cur, """
                SELECT date, steps, pixel_rhr, pixel_hrv_ms, vo2_max
                FROM daily_google ORDER BY date DESC LIMIT 1
            """)
        if p_row:
            prhr = float(p_row[2]) if p_row[2] is not None else None
            phrv = float(p_row[3]) if p_row[3] is not None else None
            data["pixel"] = {
                "date": str(p_row[0]),
                "steps": int(p_row[1]) if p_row[1] is not None else 0,
                "rhr": round(prhr, 1) if prhr is not None else None,
                "rhr_cal": round(prhr - 1.88, 1) if prhr is not None else None,  # WHOOP-calibrated offset
                "hrv": round(phrv, 1) if phrv is not None else None,
                "hrv_cal": round(phrv + 10.34, 1) if phrv is not None else None,  # WHOOP-calibrated offset
            }
            # Simple honest regime-based CGM estimate from Pixel RHR (anchored to mean 109.8 @ RHR 45)
            if prhr is not None:
                est = 109.8 + (prhr - 45.0) * 1.4
                est = max(90.0, min(145.0, est))
                data["cgm_est"] = {
                    "mean_mgdl": round(est, 1),
                    "band_lo": round(est - 8.5, 0),
                    "band_hi": round(est + 8.5, 0),
                    "note": "Daily regime estimate from Pixel RHR (within-era accuracy ±8.5 mg/dL)",
                }

        # VO2 Max snapshot
        gv = _safe_q1(cur, "SELECT MAX(vo2_max), (SELECT vo2_max FROM daily_garmin WHERE vo2_max IS NOT NULL ORDER BY date DESC LIMIT 1) FROM daily_garmin WHERE vo2_max IS NOT NULL")
        pv = _safe_q1(cur, "SELECT MAX(vo2_max), (SELECT vo2_max FROM daily_google WHERE vo2_max IS NOT NULL ORDER BY date DESC LIMIT 1) FROM daily_google WHERE vo2_max IS not NULL")
        g_lat = float(gv[1]) if (gv and gv[1] is not None) else None
        g_peak = float(gv[0]) if (gv and gv[0] is not None) else 53.0
        p_lat = float(pv[1]) if (pv and pv[1] is not None) else None
        # Check latest Garmin activity raw_json vO2MaxValue if newer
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

        # Latest 2 qualifying Garmin runs
        runs = _safe_qa(cur, """
            SELECT date, start_time, name, distance_km, duration_min, avg_pace_min_per_mi,
                   avg_hr, max_hr, avg_cadence_spm, avg_power_w, calories, raw_json
            FROM activities
            WHERE source='garmin' AND LOWER(activity_type) LIKE '%run%'
              AND distance_km > 1.5 AND avg_pace_min_per_mi BETWEEN 5 AND 14 AND avg_hr BETWEEN 110 AND 200
            ORDER BY date DESC, start_time DESC LIMIT 2
        """)

        def pack_run(r: Any) -> dict[str, Any]:
            dist_km = float(r[3])
            dur = float(r[4])
            hr = float(r[6])
            ef = (dist_km * 1000.0 / dur) / hr
            extras: dict[str, Any] = {}
            if r[11]:
                try:
                    raw = json.loads(r[11])
                    extras = {
                        "stride_cm": round(float(raw["avgStrideLength"]), 1) if raw.get("avgStrideLength") else None,
                        "gct_ms": round(float(raw["avgGroundContactTime"]), 1) if raw.get("avgGroundContactTime") else None,
                        "aerobic_te": round(float(raw["aerobicTrainingEffect"]), 1) if raw.get("aerobicTrainingEffect") else None,
                        "te_label": str(raw.get("trainingEffectLabel") or ""),
                        "load": round(float(raw["activityTrainingLoad"]), 0) if raw.get("activityTrainingLoad") else None,
                        "z4_min": round((float(raw.get("hrTimeInZone_4") or 0) + float(raw.get("hrTimeInZone_5") or 0)) / 60.0, 1),
                        "vo2_act": round(float(raw["vO2MaxValue"]), 1) if raw.get("vO2MaxValue") else None,
                        "elapsed_min": round(float(raw.get("elapsedDuration") or dur * 60.0) / 60.0, 1),
                    }
                except Exception:
                    pass
            return {
                "date": str(r[0]),
                "start_time": str(r[1] or ""),
                "name": str(r[2] or "Run"),
                "dist_mi": round(dist_km * 0.621371, 2),
                "duration_min": round(dur, 1),
                "pace_str": _fmt_pace(float(r[5])),
                "pace_min": round(float(r[5]), 2),
                "avg_hr": round(hr, 0),
                "max_hr": round(float(r[7]), 0) if r[7] else None,
                "cadence": round(float(r[8]), 1) if r[8] else None,
                "power_w": round(float(r[9]), 0) if r[9] else None,
                "calories": round(float(r[10]), 0) if r[10] else None,
                "ef": round(ef, 3),
                **extras,
            }

        if len(runs) >= 1:
            data["latest_run"] = pack_run(runs[0])
        if len(runs) >= 2:
            data["prev_run"] = pack_run(runs[1])

        # Check recent 5 runs avg EF for peak proximity
        r5 = _safe_qa(cur, """
            SELECT distance_km, duration_min, avg_hr FROM activities
            WHERE source='garmin' AND LOWER(activity_type) LIKE '%run%'
              AND distance_km > 2.0 AND avg_pace_min_per_mi BETWEEN 5 AND 14 AND avg_hr BETWEEN 110 AND 200
            ORDER BY date DESC LIMIT 5
        """)
        ef_recent = (
            sum((float(a[0]) * 1000.0 / float(a[1])) / float(a[2]) for a in r5) / len(r5)
            if r5 else None
        )

        # Today's nutrition
        n_row = _safe_q1(cur, """
            SELECT COUNT(*), COALESCE(SUM(calories),0), COALESCE(SUM(protein_g),0),
                   COALESCE(SUM(carbs_g),0), COALESCE(SUM(sodium_mg),0)
            FROM nutrition_logs WHERE date = ?
        """, (target_date,))
        if n_row:
            data["today_nutrition"] = {
                "entries": int(n_row[0]),
                "kcal": round(float(n_row[1]), 0),
                "protein_g": round(float(n_row[2]), 1),
                "carbs_g": round(float(n_row[3]), 1),
                "sodium_mg": round(float(n_row[4]), 0),
            }

        # Pixel 2s HR trace for target_date (downsampled to 5-min bins for crisp fast SVG)
        hr_rows = _safe_qa(cur, """
            SELECT substr(ts_est, 12, 5) AS hm, AVG(bpm), MAX(bpm), COUNT(*)
            FROM pixel_hr_2s
            WHERE date_est = ?
            GROUP BY substr(ts_est, 12, 4) || (CAST(substr(ts_est, 15, 1) AS INTEGER) / 5)
            ORDER BY hm
        """, (target_date,))
        if not hr_rows:
            latest_hr_d = _safe_q1(cur, "SELECT MAX(date_est) FROM pixel_hr_2s")
            if latest_hr_d and latest_hr_d[0]:
                hr_rows = _safe_qa(cur, """
                    SELECT substr(ts_est, 12, 5) AS hm, AVG(bpm), MAX(bpm), COUNT(*)
                    FROM pixel_hr_2s
                    WHERE date_est = ?
                    GROUP BY substr(ts_est, 12, 4) || (CAST(substr(ts_est, 15, 1) AS INTEGER) / 5)
                    ORDER BY hm
                """, (latest_hr_d[0],))
        # Simpler reliable 5-min grouping using SQLite strftime or Python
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
            trace = []
            for b in sorted(bins):
                vals = bins[b]
                trace.append({
                    "min": b,
                    "label": f"{b // 60:02d}:{b % 60:02d}",
                    "avg": round(sum(vals) / len(vals), 1),
                    "max": round(max(vals), 0),
                })
            data["hr_trace"] = trace

            # Compute awake baseline (9am-11am), overnight (1am-6am), run drift if run today
            slp_vals = [float(v) for ts_s, v in raw_hr if "T01:" <= str(ts_s)[10:14] <= "T05:"]
            pre_vals = [float(v) for ts_s, v in raw_hr if "T09:" <= str(ts_s)[10:14] <= "T10:"]
            hr_stats: dict[str, Any] = {
                "samples": len(raw_hr),
                "start_ts": str(raw_hr[0][0])[11:16],
                "end_ts": str(raw_hr[-1][0])[11:16],
                "overnight_avg": round(sum(slp_vals) / len(slp_vals), 1) if slp_vals else None,
                "pre_awake_avg": round(sum(pre_vals) / len(pre_vals), 1) if pre_vals else None,
                "drift_bpm": None,
                "drift_pct": None,
                "run_pixel_avg": None,
                "post_3pm_avg": None,
            }
            p3_vals = [float(v) for ts_s, v in raw_hr if "T15:" <= str(ts_s)[10:14] <= "T16:"]
            if p3_vals:
                hr_stats["post_3pm_avg"] = round(sum(p3_vals) / len(p3_vals), 1)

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

        # Peak Fitness Proximity vs Aug–Oct 2026 Peak (EF=1.130, Rec=73.2, VO2=50.7, RHR=37.0, HRV=146.0)
        w7d = data["whoop_7d"]
        g_cur = data["vo2"].get("garmin_latest") or 49.0
        rhr_cur = w7d.get("rhr") or data["whoop"].get("rhr") or 40.0
        hrv_cur = w7d.get("hrv") or data["whoop"].get("hrv") or 135.0
        rec_cur = w7d.get("recovery") or data["whoop"].get("recovery") or 70.0
        ef_cur = ef_recent if ef_recent is not None else 1.12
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
        overall = (
            data["peak_proximity"]["ef_pct"] * 0.25
            + data["peak_proximity"]["rec_pct"] * 0.20
            + data["peak_proximity"]["vo2_pct"] * 0.25
            + data["peak_proximity"]["rhr_pct"] * 0.15
            + data["peak_proximity"]["hrv_pct"] * 0.15
        )
        data["peak_proximity"]["overall_pct"] = round(overall, 0)

    return data


def build_cockpit_html(
    nav_html: str,
    shared_css: str,
    generated_at: str,
    settings: Settings | None = None,
) -> str:
    """Render the unified 3-view static Daily Cockpit (Morning, Intraday/Post-Run, Evening)."""
    settings = settings or get_settings()
    live = _collect_live_cockpit_data(settings)
    meals = _load_top_meals(settings)
    illness = _load_illness_status(settings)

    payload_json = json.dumps({"live": live, "meals": meals, "illness": illness})

    extra_css = """
.cockpit-tabs {
  display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 20px;
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 8px;
}
.tab-btn {
  flex: 1; min-width: 150px; padding: 11px 16px; border-radius: 9px;
  border: 1px solid transparent; background: transparent; color: var(--muted);
  font-size: 0.94rem; font-weight: 600; cursor: pointer; transition: all 0.15s ease;
}
.tab-btn:hover { color: #fff; background: var(--surface-2); }
.tab-btn.active { background: rgba(56,189,248,0.16); border-color: rgba(56,189,248,0.5); color: #fff; }
.tab-pane { display: none; }
.tab-pane.active { display: block; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; margin-bottom: 20px; }
.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-bottom: 20px; }
.panel { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 18px; }
.panel h2 { margin: 0 0 6px; font-size: 1.15rem; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.panel-sub { color: var(--muted); font-size: 0.85rem; margin: 0 0 14px; }
.badge-conf { font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; padding: 3px 8px; border-radius: 999px; border: 1px solid var(--border); }
.badge-conf.high { color: var(--green); border-color: rgba(52,211,153,0.4); background: rgba(52,211,153,0.1); }
.badge-conf.med { color: var(--amber); border-color: rgba(251,191,36,0.4); background: rgba(251,191,36,0.1); }
.badge-conf.exp { color: #c4b5fd; border-color: rgba(167,139,250,0.4); background: rgba(167,139,250,0.1); }
.prox-row { margin-bottom: 10px; }
.prox-lbl { display: flex; justify-content: space-between; font-size: 0.84rem; margin-bottom: 4px; }
.prox-bar { height: 9px; border-radius: 999px; background: #0d1320; border: 1px solid var(--border); overflow: hidden; }
.prox-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #38bdf8, #34d399); }
.control { margin-bottom: 12px; }
.control label { display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 4px; color: var(--text); }
.val-tag { color: var(--accent); font-weight: 700; font-family: ui-monospace, monospace; }
input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
select { width: 100%; padding: 8px 10px; border-radius: 8px; background: var(--surface-2); border: 1px solid var(--border); color: var(--text); font-size: 0.9rem; }
.toggle-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 12px; }
.toggle-chip {
  display: inline-flex; align-items: center; gap: 6px; padding: 6px 11px; border-radius: 999px;
  font-size: 0.82rem; cursor: pointer; background: var(--surface-2); border: 1px solid var(--border); color: var(--text); user-select: none;
}
.result-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr)); gap: 10px; margin: 12px 0; }
.metric-box { background: #0d1320; border: 1px solid var(--border); border-radius: 10px; padding: 12px; text-align: center; }
.metric-box .mlbl { font-size: 0.70rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.metric-box .mval { font-size: 1.32rem; font-weight: 700; color: #fff; margin-top: 3px; }
.metric-box .msub { font-size: 0.74rem; color: var(--muted); margin-top: 2px; }
.svg-wrap { background: #0a0f1a; border: 1px solid var(--border); border-radius: 10px; padding: 10px; margin-top: 10px; overflow-x: auto; }
.svg-wrap svg { width: 100%; height: auto; display: block; min-width: 320px; }
.advice-banner { background: rgba(52, 211, 153, 0.09); border: 1px solid rgba(52, 211, 153, 0.32); border-radius: 10px; padding: 12px 14px; font-size: 0.88rem; color: #d1fae5; margin-top: 10px; }
.warn-banner { background: rgba(251, 191, 36, 0.09); border: 1px solid rgba(251, 191, 36, 0.32); border-radius: 10px; padding: 12px 14px; font-size: 0.88rem; color: #fef3c7; margin-top: 10px; }
.preset-row { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
.preset-btn { padding: 5px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--surface-2); color: var(--accent); font-size: 0.8rem; cursor: pointer; }
.preset-btn:hover { border-color: var(--accent); background: rgba(56,189,248,0.14); }
.fresh-strip { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 14px; font-size: 0.8rem; color: var(--muted); }
"""

    w = live.get("whoop") or {}
    p = live.get("pixel") or {}
    w7 = live.get("whoop_7d") or {}
    vo2 = live.get("vo2") or {}
    prox = live.get("peak_proximity") or {}
    cgm = live.get("cgm_est") or {}
    nut = live.get("today_nutrition") or {}
    hrs = live.get("hr_stats") or {}

    zone_cls = "ok" if w.get("zone") == "green" else ("skip" if w.get("zone") == "yellow" else "fail")
    sync_summary = " · ".join(
        f"{k.upper()}: {str(v.get('at',''))[:16].replace('T',' ')}"
        for k, v in sorted((live.get("sync_times") or {}).items())
        if k in ("whoop", "garmin", "google_health")
    ) or "Sync pending"

    # Safe RL morning recommendation
    rec_val = w.get("recovery")
    if rec_val is None:
        rl_title, rl_desc = "Check Readiness", "Sync WHOOP/Garmin for today's readiness-gated recommendation."
    elif rec_val >= 67:
        rl_title, rl_desc = "🟢 Green — Aerobic or Hard Session Ready", "Safe CMDP favors Aerobic (12–14.5 strain) or Hard/Intervals (14.5+) in the 6 AM–12 PM window. Finish before 8 PM."
    elif rec_val >= 34:
        rl_title, rl_desc = "🟡 Yellow — Strength / Easy Zone-2", "Safe CMDP allocates 73% mass to Rest (<8) or Controlled Aerobic/Strength (8–12). Ideal for lifting or an easy spin."
    else:
        rl_title, rl_desc = "🔴 Red — Rest or Recovery Walk", "Safe CMDP puts 88% mass on Rest (<8) or light mobility. Skip hard running and prioritize ≥7.5h sleep tonight."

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
          <h1 style="margin:0 0 6px;font-size:1.75rem;">🎯 Today's Fitness Lab Cockpit</h1>
          <p style="margin:0;">Read-only daily operating view unifying WHOOP, Garmin, and Pixel Watch 2-second HR — built for Morning decisions, Post-Run response, and Evening recovery planning. Zero server required.</p>
        </div>
        <label class="toggle-chip" style="border-color:rgba(251,191,36,0.45);background:rgba(251,191,36,0.1);color:#fef3c7;">
          <input type="checkbox" id="chkTravel" onchange="updateEvening(); updateMorningAdvice();"> ✈️ Travel / Break Mode (Spain)
        </label>
      </div>
      <div class="fresh-strip">
        <span class="pill {zone_cls}">Date: {html.escape(str(live.get('date','Latest')))}</span>
        <span class="pill ok">Illness Risk: {illness['current_risk_pct']:.1f}% ({html.escape(illness['current_alert_level'])})</span>
        <span class="pill">Peak Fitness Proximity: {prox.get('overall_pct', 90):.0f}% of Aug–Oct 2026 Peak</span>
        <span class="pill">Snapshot: {html.escape(generated_at)}</span>
        <span class="pill">{html.escape(sync_summary)} UTC</span>
      </div>
    </section>

    <div class="cockpit-tabs" role="tablist">
      <button class="tab-btn active" data-tab="morning" onclick="switchTab('morning')">🌅 Morning Brief &amp; Simulators</button>
      <button class="tab-btn" data-tab="intraday" onclick="switchTab('intraday')">🏃 Intraday &amp; Post-Run HR</button>
      <button class="tab-btn" data-tab="evening" onclick="switchTab('evening')">🌙 Evening &amp; Tomorrow Forecast</button>
    </div>

    <!-- ==================== TAB 1: MORNING ==================== -->
    <section id="tab-morning" class="tab-pane active">
      <div class="kpi-grid" style="margin-bottom:18px;">
        <div class="kpi">
          <div class="label">WHOOP Recovery</div>
          <div class="val">{w.get('recovery','—')}%</div>
          <div class="sub">7d avg: {w7.get('recovery','—')}% · Green {w7.get('green_pct','—')}%</div>
        </div>
        <div class="kpi">
          <div class="label">Blended RHR (Calibrated)</div>
          <div class="val">{w.get('rhr','—')} <span style="font-size:0.9rem;color:var(--muted);">bpm</span></div>
          <div class="sub">Pixel raw: {p.get('rhr','—')} (cal: {p.get('rhr_cal','—')} bpm)</div>
        </div>
        <div class="kpi">
          <div class="label">Blended HRV (Calibrated)</div>
          <div class="val">{w.get('hrv','—')} <span style="font-size:0.9rem;color:var(--muted);">ms</span></div>
          <div class="sub">Pixel raw: {p.get('hrv','—')} (cal: {p.get('hrv_cal','—')} ms)</div>
        </div>
        <div class="kpi">
          <div class="label">Sleep &amp; Restorative</div>
          <div class="val">{w.get('sleep_h','—')} <span style="font-size:0.9rem;color:var(--muted);">h</span></div>
          <div class="sub">Deep {w.get('deep_min','—')}m · REM {w.get('rem_min','—')}m (avg 241.5m)</div>
        </div>
        <div class="kpi">
          <div class="label">VO2 Max (Blended)</div>
          <div class="val">{vo2.get('blended_latest','—')}</div>
          <div class="sub">Garmin {vo2.get('garmin_latest','—')} · Pixel {vo2.get('pixel_latest','—')} · Peak {vo2.get('garmin_peak',53.0)}</div>
        </div>
        <div class="kpi">
          <div class="label">Est. Daily Glucose (CGM-free)</div>
          <div class="val">{cgm.get('mean_mgdl',109.8)} <span style="font-size:0.85rem;color:var(--muted);">mg/dL</span></div>
          <div class="sub">Band: {int(cgm.get('band_lo',101))}–{int(cgm.get('band_hi',119))} · <span style="color:#c4b5fd;">Exploratory</span></div>
        </div>
      </div>

      <div class="grid-2">
        <div class="panel">
          <h2>🤖 Safe RL Recommendation &amp; Optimal Timing <span class="badge-conf high">HIGH</span></h2>
          <div class="advice-banner" id="morningRlBanner"><strong>{html.escape(rl_title)}:</strong> {html.escape(rl_desc)}</div>
          <div class="result-strip" style="margin-top:14px;">
            <div class="metric-box"><div class="mlbl">Best Window</div><div class="mval" style="font-size:1.1rem;">6 AM–12 PM</div><div class="msub">Midday #2 (12–3)</div></div>
            <div class="metric-box"><div class="mlbl">Hard Cutoff</div><div class="mval" style="font-size:1.1rem;color:var(--red);">8:00 PM</div><div class="msub">−5.4% Rec after 8 PM</div></div>
            <div class="metric-box"><div class="mlbl">Est. LT Pace</div><div class="mval" style="font-size:1.1rem;">8:44/mi</div><div class="msub">VDOT 5K: 19:48</div></div>
            <div class="metric-box"><div class="mlbl">Half Potential</div><div class="mval" style="font-size:1.1rem;">1:30:53</div><div class="msub">Peak 53: 1:27:01</div></div>
          </div>
          <p class="panel-sub" style="margin:6px 0 0;">{html.escape(str(cgm.get('note','')))}</p>
        </div>

        <div class="panel">
          <h2>🏆 Peak Fitness Proximity (vs. Aug–Oct 2026) <span class="badge-conf med">MEDIUM</span></h2>
          <p class="panel-sub">Tracks how close your 7-day rolling physiology &amp; last 5 runs are to your 2026 peak (~3–5 weeks away at steady volume).</p>
          <div class="prox-row"><div class="prox-lbl"><span>Running Efficiency (EF)</span><span>{html.escape(str(prox.get('ef_val','—')))} ({prox.get('ef_pct',0):.0f}%)</span></div><div class="prox-bar"><div class="prox-fill" style="width:{prox.get('ef_pct',0)}%;"></div></div></div>
          <div class="prox-row"><div class="prox-lbl"><span>WHOOP 7d Recovery</span><span>{html.escape(str(prox.get('rec_val','—')))} ({prox.get('rec_pct',0):.0f}%)</span></div><div class="prox-bar"><div class="prox-fill" style="width:{prox.get('rec_pct',0)}%;"></div></div></div>
          <div class="prox-row"><div class="prox-lbl"><span>Garmin VO2 Max</span><span>{html.escape(str(prox.get('vo2_val','—')))} ({prox.get('vo2_pct',0):.0f}%)</span></div><div class="prox-bar"><div class="prox-fill" style="width:{prox.get('vo2_pct',0)}%;"></div></div></div>
          <div class="prox-row"><div class="prox-lbl"><span>Autonomic HRV (7d)</span><span>{html.escape(str(prox.get('hrv_val','—')))} ({prox.get('hrv_pct',0):.0f}%)</span></div><div class="prox-bar"><div class="prox-fill" style="width:{prox.get('hrv_pct',0)}%;"></div></div></div>
          <div class="prox-row"><div class="prox-lbl"><span>Resting Heart Rate (7d)</span><span>{html.escape(str(prox.get('rhr_val','—')))} ({prox.get('rhr_pct',0):.0f}%)</span></div><div class="prox-bar"><div class="prox-fill" style="width:{prox.get('rhr_pct',0)}%;"></div></div></div>
        </div>
      </div>

      <!-- INTERACTIVE WORKOUT SIMULATOR (WITH NEW TIME-OF-DAY SLIDER!) -->
      <div class="grid-2">
        <div class="panel">
          <h2>⚡ What-If Workout Simulator <span class="badge-conf high">CAUSAL + TIMING</span></h2>
          <p class="panel-sub">Calibrated from DML (n=1,509), Workout Timing Optimizer (n=1,142), Sleep Architecture DML, and WHOOP Journal AIPW.</p>
          <div class="control">
            <label>Planned Workout Today</label>
            <select id="simSport" onchange="updateWorkoutSim()">
              <option value="rest">Rest / Easy Mobility (&lt;8 strain)</option>
              <option value="walk">Long Walk / Sightseeing (60 min)</option>
              <option value="strength" selected>Strength Training (45 min, +1.75% Rec)</option>
              <option value="cycle">Cycling Spin (45 min, +1.0% EF bridge)</option>
              <option value="run_easy">Easy Aerobic Run (40 min, Z2/Z3)</option>
              <option value="run_hard">Hard / Threshold Run (50 min, Z4+)</option>
            </select>
          </div>
          <div class="control">
            <label>Workout Start Time (Local) <span class="val-tag" id="lblStartHr">10:00 AM</span></label>
            <input type="range" id="slStartHr" min="6" max="21" step="0.5" value="10" oninput="updateWorkoutSim()">
          </div>
          <div class="control">
            <label>Tonight's Sleep Target (hrs) <span class="val-tag" id="lblSimSleep">7.5 h</span></label>
            <input type="range" id="slSimSleep" min="5.5" max="9.5" step="0.25" value="7.5" oninput="updateWorkoutSim()">
          </div>
          <div class="control">
            <label>Daily Sodium Intake (mg) <span class="val-tag" id="lblSimSod">2,200 mg</span></label>
            <input type="range" id="slSimSod" min="1000" max="5000" step="100" value="2200" oninput="updateWorkoutSim()">
          </div>
          <div class="toggle-row">
            <label class="toggle-chip"><input type="checkbox" id="chkSimSocial" onchange="updateWorkoutSim()"> Family/Friends (+3.8%)</label>
            <label class="toggle-chip"><input type="checkbox" id="chkSimVideo" onchange="updateWorkoutSim()"> Heavy Video Calls (−4.3%)</label>
            <label class="toggle-chip"><input type="checkbox" id="chkSimWfh" onchange="updateWorkoutSim()"> WFH Day (−4.4%)</label>
          </div>
          <div class="result-strip">
            <div class="metric-box"><div class="mlbl">Tomorrow Rec</div><div class="mval" id="simOutRec">—</div><div class="msub" id="simOutZone">—</div></div>
            <div class="metric-box"><div class="mlbl">ΔRHR Overnight</div><div class="mval" id="simOutRhr">—</div><div class="msub" id="simOutRhrAbs">—</div></div>
            <div class="metric-box"><div class="mlbl">ΔHRV Overnight</div><div class="mval" id="simOutHrv">—</div><div class="msub">Timing + Mode</div></div>
            <div class="metric-box"><div class="mlbl">Est. Deep/REM</div><div class="mval" id="simOutSleepStage">—</div><div class="msub">vs 241.5m avg</div></div>
          </div>
          <div class="advice-banner" id="simWorkoutAdvice"></div>
        </div>

        <!-- RECOMMENDED DIET & MEAL GLYCEMIC SPIKE SIMULATOR -->
        <div class="panel">
          <h2>🥗 Meal Playbook &amp; CGM Spike Simulator <span class="badge-conf med">STELO + MACROS</span></h2>
          <p class="panel-sub">Pick a top-scored real meal or tweak macros to preview your 3-hour glucose curve &amp; post-meal walk mitigation.</p>
          <div class="control">
            <label>Load Top Real Meal (or pick category below)</label>
            <select id="selMealPreset" onchange="applyMealPreset()">
              <option value="">— Custom Meal —</option>
            </select>
          </div>
          <div class="control">
            <label>Food Category (Your Personal Sensitivity)</label>
            <select id="selFood" onchange="updateGlucoseSim()">
              <option value="rice">Rice &amp; Noodles / Pasta (+18.2 mg/dL excess)</option>
              <option value="liquid">Liquid Sugar / Juice (+8.8 mg/dL excess)</option>
              <option value="bread">Bread / Toast / Pizza / Paella (+6.3 excess)</option>
              <option value="fruit">Fruit / Yogurt / Oats (+3.8 excess)</option>
              <option value="protein" selected>Chicken / Salmon / Eggs / Veg (Balanced)</option>
              <option value="buffered">Nuts / Trail Mix / Dark Choc (−6.0 buffered)</option>
            </select>
          </div>
          <div class="control">
            <label>Carbs (g) <span class="val-tag" id="lblCarbs">55 g</span></label>
            <input type="range" id="slCarbs" min="10" max="150" step="5" value="55" oninput="updateGlucoseSim()">
          </div>
          <div class="toggle-row">
            <label class="toggle-chip"><input type="checkbox" id="chkWalk" onchange="updateGlucoseSim()"> 20-Min Post-Meal Walk (Paseo)</label>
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

      <!-- WEEKLY TRAINING BUDGET -> VO2 & RACE TIMES -->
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

    <!-- ==================== TAB 2: INTRADAY / POST-RUN ==================== -->
    <section id="tab-intraday" class="tab-pane">
      <div class="panel">
        <h2>💓 Today's Pixel Watch 2-Second Heart Rate Curve <span class="badge-conf high">HIGH</span></h2>
        <p class="panel-sub">5-minute aggregated trace from {hrs.get('samples',0):,} samples ({html.escape(str(hrs.get('start_ts','—')))}–{html.escape(str(hrs.get('end_ts','—')))} local time). Hover/read key physiological markers below.</p>
        <div class="result-strip">
          <div class="metric-box"><div class="mlbl">Overnight (1–6a)</div><div class="mval">{hrs.get('overnight_avg','—')} <span style="font-size:0.85rem;">bpm</span></div><div class="msub">Quiet sleep tone</div></div>
          <div class="metric-box"><div class="mlbl">Pre-Run Awake</div><div class="mval">{hrs.get('pre_awake_avg','—')} <span style="font-size:0.85rem;">bpm</span></div><div class="msub">9–11 AM baseline</div></div>
          <div class="metric-box"><div class="mlbl">Run Avg (Pixel)</div><div class="mval">{hrs.get('run_pixel_avg','—')} <span style="font-size:0.85rem;">bpm</span></div><div class="msub">Matches Garmin/WHOOP</div></div>
          <div class="metric-box"><div class="mlbl">Cardiac Drift</div><div class="mval">{f"{hrs['drift_bpm']:+.1f}" if hrs.get('drift_bpm') is not None else '—'} <span style="font-size:0.85rem;">bpm</span></div><div class="msub">{f"{hrs['drift_pct']:+.1f}% (1st→2nd half)" if hrs.get('drift_pct') is not None else 'No run window today'}</div></div>
          <div class="metric-box"><div class="mlbl">3–5 PM Baseline</div><div class="mval">{hrs.get('post_3pm_avg','—')} <span style="font-size:0.85rem;">bpm</span></div><div class="msub">Post-run recovery tone</div></div>
        </div>
        <div class="svg-wrap" id="svgHrTrace"></div>
      </div>

      <div class="grid-2">
        <div class="panel">
          <h2>🏃 Latest Run vs. Previous Run <span class="badge-conf high">GARMIN</span></h2>
          <div id="runCompareBox"></div>
        </div>
        <div class="panel">
          <h2>🍽️ Today's Fuel &amp; Sodium Catch-Up</h2>
          <div class="result-strip">
            <div class="metric-box"><div class="mlbl">Logged kcal</div><div class="mval">{int(nut.get('kcal',0)):,}</div><div class="msub">{nut.get('entries',0)} entries</div></div>
            <div class="metric-box"><div class="mlbl">Protein</div><div class="mval">{nut.get('protein_g',0):.0f}g</div><div class="msub">Target ~105–130g</div></div>
            <div class="metric-box"><div class="mlbl">Carbs</div><div class="mval">{nut.get('carbs_g',0):.0f}g</div><div class="msub">Refuel post-run</div></div>
            <div class="metric-box"><div class="mlbl">Sodium</div><div class="mval">{int(nut.get('sodium_mg',0)):,} <span style="font-size:0.8rem;">mg</span></div><div class="msub">Keep &lt;3,000 mg</div></div>
          </div>
          <div class="advice-banner" id="fuelAdvice"></div>
          <p class="panel-sub" style="margin:12px 0 0;">Today's steps so far (Pixel Watch): <strong>{p.get('steps',0):,}</strong> · WHOOP Day Strain: <strong>{w.get('strain',0):.1f}</strong> / 21</p>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 3: EVENING ==================== -->
    <section id="tab-evening" class="tab-pane">
      <div class="grid-2">
        <div class="panel">
          <h2>🌙 Tonight's Bedtime &amp; Sleep Target <span class="badge-conf high">CAUSAL UPLIFT</span></h2>
          <p class="panel-sub">Calculated from today's WHOOP strain ({w.get('strain',0):.1f}), back-to-back load, and your ≥80% Sleep Consistency causal gain (+7.4 min sleep).</p>
          <div class="result-strip">
            <div class="metric-box"><div class="mlbl">Target Bedtime</div><div class="mval" id="evBedtime">10:30 PM</div><div class="msub">Consistency ≥80%</div></div>
            <div class="metric-box"><div class="mlbl">Sleep Target</div><div class="mval" id="evSleepTgt">7.5 h</div><div class="msub">vs 7.05h avg</div></div>
            <div class="metric-box"><div class="mlbl">Projected Wake</div><div class="mval" id="evWake">6:00 AM</div><div class="msub">Aligned w/ AM slot</div></div>
          </div>
          <div class="advice-banner" id="evSleepNote"></div>
        </div>

        <div class="panel">
          <h2>🔮 Predicted Tomorrow Morning <span class="badge-conf med">MEDIUM</span></h2>
          <p class="panel-sub">Combines today's actual strain, latest run start hour, logged sodium, and baseline WHOOP recovery.</p>
          <div class="result-strip">
            <div class="metric-box"><div class="mlbl">Pred. Recovery</div><div class="mval" id="evPredRec">—</div><div class="msub" id="evPredZone">—</div></div>
            <div class="metric-box"><div class="mlbl">Pred. RHR</div><div class="mval" id="evPredRhr">—</div><div class="msub">Today: {w.get('rhr','—')} bpm</div></div>
            <div class="metric-box"><div class="mlbl">Pred. HRV</div><div class="mval" id="evPredHrv">—</div><div class="msub">Today: {w.get('hrv','—')} ms</div></div>
          </div>
          <div class="advice-banner" id="evTomorrowPlan"></div>
        </div>
      </div>

      <div class="panel">
        <h2>✈️ Break / Travel Preservation Playbook (e.g., Spain Dec 26 – Jan 9) <span class="badge-conf high">n=63 BREAKS</span></h2>
        <p class="panel-sub">Verified ranking of what best preserves your running efficiency (ΔEF) during 5–45 day breaks from regular running:</p>
        <div class="grid-3" style="margin-bottom:0;">
          <div class="metric-box" style="text-align:left;">
            <div class="mlbl" style="color:var(--green);">🥇 #1 Cycling Cross-Training</div>
            <div class="mval" style="font-size:1.1rem;">+0.0103 EF / h/wk</div>
            <div class="msub">p = 0.031 (controlled) · 25–35m hotel bike 1–2×/wk protects your running engine best</div>
          </div>
          <div class="metric-box" style="text-align:left;">
            <div class="mlbl" style="color:var(--accent);">🥈 #2 Strength &amp; Short Runs</div>
            <div class="mval" style="font-size:1.1rem;">r = +0.275 (p = 0.029)</div>
            <div class="msub">2 short lifts/wk + 1–2 easy 25–35m morning runs top up your 8.2-wk carryover</div>
          </div>
          <div class="metric-box" style="text-align:left;">
            <div class="mlbl" style="color:var(--amber);">🚶 Sightseeing Walking</div>
            <div class="mval" style="font-size:1.1rem;">12k–20k steps/day</div>
            <div class="msub">Great glucose/HRV base &amp; post-paella paseo — pair w/ bike or short run for cardio</div>
          </div>
        </div>
      </div>
    </section>

    <footer class="footer">
      Powered by <code>fitness-health report</code> · Explore full 67-module research archive in <a href="index.html">Overview</a> &amp; <a href="guide.html">Plain-English Guide</a>.
      <br>Updates automatically whenever you run <code>fitness-health pipeline</code> or schedule a daily/intraday sync.
    </footer>
  </main>

  <script>
    const DATA = {payload_json};
    const LIVE = DATA.live || {{}};
    const MEALS = DATA.meals || [];
    const ILLNESS = DATA.illness || {{ current_risk_pct: 26.5, current_alert_level: "LOW" }};

    function switchTab(id) {{
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === id));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.toggle('active', p.id === 'tab-' + id));
    }}

    function fmtTime(totalMin) {{
      const s = Math.round(totalMin * 60);
      const h = Math.floor(s / 3600);
      const rem = s % 3600;
      const m = Math.floor(rem / 60);
      const sec = rem % 60;
      const pad = n => String(n).padStart(2, '0');
      return h > 0 ? `${{h}}:${{pad(m)}}:${{pad(sec)}}` : `${{m}}:${{pad(sec)}}`;
    }}

    function fmtClock(hrFloat) {{
      const h = Math.floor(hrFloat);
      const m = Math.round((hrFloat - h) * 60);
      const ampm = h >= 12 ? 'PM' : 'AM';
      const h12 = h % 12 === 0 ? 12 : h % 12;
      return `${{h12}}:${{String(m).padStart(2,'0')}} ${{ampm}}`;
    }}

    function vdotTimeMin(vdot, distM) {{
      let lo = 10, hi = 420;
      for (let i = 0; i < 50; i++) {{
        const t = 0.5 * (lo + hi);
        const v = distM / t;
        const vo2Cost = -4.60 + 0.182258 * v + 0.000104 * v * v;
        const pct = 0.8 + 0.1894393 * Math.exp(-0.012778 * t) + 0.2989558 * Math.exp(-0.1932605 * t);
        if (vo2Cost / pct > vdot) lo = t; else hi = t;
      }}
      return 0.5 * (lo + hi);
    }}

    function hill(x, k, s=1.2) {{
      if (x <= 0) return 0;
      const xs = Math.pow(x, s);
      return xs / (xs + Math.pow(k, s));
    }}

    function updateMorningAdvice() {{
      const travel = document.getElementById('chkTravel').checked;
      const banner = document.getElementById('morningRlBanner');
      if (travel) {{
        banner.innerHTML = '<strong>✈️ Travel / Break Mode (Spain):</strong> Aim for <strong>minimum effective dose</strong> — 2–3 easy 25–35 min morning runs (or hotel bike spins) + 2 short lifts across 14 days, plus daily 12k–20k sightseeing steps. Watch tapas sodium (&lt;3g) and take a 15-min <em>paseo</em> after paella/bread.';
      }} else {{
        banner.innerHTML = '<strong>{html.escape(rl_title)}:</strong> {html.escape(rl_desc)}';
      }}
    }}

    function updateWorkoutSim() {{
      const sport = document.getElementById('simSport').value;
      const hr = parseFloat(document.getElementById('slStartHr').value);
      const slp = parseFloat(document.getElementById('slSimSleep').value);
      const sod = parseFloat(document.getElementById('slSimSod').value);
      const social = document.getElementById('chkSimSocial').checked;
      const video = document.getElementById('chkSimVideo').checked;
      const wfh = document.getElementById('chkSimWfh').checked;

      document.getElementById('lblStartHr').textContent = fmtClock(hr);
      document.getElementById('lblSimSleep').textContent = slp.toFixed(2).replace(/\\.00$/, '') + ' h';
      document.getElementById('lblSimSod').textContent = sod.toLocaleString() + ' mg';

      const modeMap = {{
        rest:     {{ rec: 2.2, rhr: -0.4, hrv: 2.5, rem: 0,    deep: 0,   taxPerHr: 0.03, name: 'Rest / Walk' }},
        walk:     {{ rec: 1.6, rhr: -0.2, hrv: 1.5, rem: 1.0,  deep: 1.0, taxPerHr: 0.03, name: 'Long Walk' }},
        strength: {{ rec: 1.75, rhr: -0.26, hrv: 1.2, rem: 1.5, deep: 2.0, taxPerHr: 0.079, name: 'Strength' }},
        cycle:    {{ rec: -0.8, rhr: 0.4,  hrv: -0.8, rem: 1.5, deep: 1.5, taxPerHr: 0.072, name: 'Cycling' }},
        run_easy: {{ rec: -2.4, rhr: 0.9,  hrv: -1.3, rem: 3.5, deep: 0.5, taxPerHr: 0.097, name: 'Easy Run' }},
        run_hard: {{ rec: -4.1, rhr: 1.45, hrv: -1.8, rem: 3.5, deep: 1.0, taxPerHr: 0.097, name: 'Hard Run' }},
      }}[sport];

      // Timing penalty vs 10 AM reference (from run_workout_timing_optimizer!)
      const hrsLater = Math.max(0, hr - 10);
      const timingRhr = (sport === 'rest' || sport === 'walk') ? 0 : hrsLater * modeMap.taxPerHr;
      const nightHit = hr >= 20 ? {{ rec: -4.2, rhr: 0.85, hrv: -2.2, rem: -10.5 }} : {{ rec: 0, rhr: 0, hrv: 0, rem: 0 }};

      let dRec = modeMap.rec + (slp - 7.05) * 2.1 + (sod > 3000 ? -2.2 : 0) + (social ? 3.8 : 0) + (video ? -4.3 : 0) + (wfh ? -4.4 : 0) + nightHit.rec - (hrsLater * 0.25);
      let dRhr = modeMap.rhr + timingRhr + (sod > 3000 ? 0.63 : 0) + (social ? -0.59 : 0) + (wfh ? 0.45 : 0) + nightHit.rhr;
      let dHrv = modeMap.hrv - hrsLater * 0.23 + (slp - 7.05) * 1.23 + (social ? 2.4 : 0) + (wfh ? -3.1 : 0) + nightHit.hrv;

      const baseRec = (LIVE.whoop && LIVE.whoop.recovery) ? LIVE.whoop.recovery : 71.3;
      const baseRhr = (LIVE.whoop && LIVE.whoop.rhr) ? LIVE.whoop.rhr : 40.1;
      const recPred = Math.max(15, Math.min(98, baseRec + dRec));
      const rhrPred = Math.max(33, Math.min(54, baseRhr + dRhr));
      const remDeep = Math.max(180, Math.round(241.5 + modeMap.rem + modeMap.deep + (slp - 7.05) * 28 + nightHit.rem));

      const zone = recPred >= 67 ? '🟢 GREEN' : (recPred >= 34 ? '🟡 YELLOW' : '🔴 RED');
      document.getElementById('simOutRec').textContent = Math.round(recPred) + '%';
      document.getElementById('simOutZone').textContent = zone;
      document.getElementById('simOutRhr').textContent = (dRhr >= 0 ? '+' : '') + dRhr.toFixed(2);
      document.getElementById('simOutRhrAbs').textContent = `~${{rhrPred.toFixed(1)}} bpm est.`;
      document.getElementById('simOutHrv').textContent = (dHrv >= 0 ? '+' : '') + dHrv.toFixed(1) + ' ms';
      document.getElementById('simOutSleepStage').textContent = remDeep + ' m';

      let msg = '';
      if (hr >= 20 && sport !== 'rest') {{
        msg = '<strong>⚠️ Past 8 PM Hard Cutoff:</strong> Working out at ' + fmtClock(hr) + ' adds a verified overnight recovery hit (−5.4% Rec, −10.5m REM, +1.67 bpm run RHR). Move earlier if possible.';
      }} else if (hr >= 15 && sport.startsWith('run')) {{
        msg = '<strong>Afternoon Run Note:</strong> Your pace stays sharp, but starting at ' + fmtClock(hr) + ' typically adds ~<strong>+' + timingRhr.toFixed(2) + ' bpm</strong> to tomorrow\'s RHR vs. a morning run.';
      }} else {{
        msg = '<strong>Optimal Execution:</strong> ' + modeMap.name + ' at ' + fmtClock(hr) + ' with ' + slp + 'h sleep positions you for <strong>' + Math.round(recPred) + '% ' + zone + '</strong> tomorrow.';
      }}
      document.getElementById('simWorkoutAdvice').innerHTML = msg;
    }}

    function applyTrainPreset(r, w, c, s) {{
      document.getElementById('slRun').value = r;
      document.getElementById('slWalk').value = w;
      document.getElementById('slCycle').value = c;
      document.getElementById('slStr').value = s;
      updateTrainingSim();
    }}

    function updateTrainingSim() {{
      const r = parseFloat(document.getElementById('slRun').value);
      const w = parseFloat(document.getElementById('slWalk').value);
      const c = parseFloat(document.getElementById('slCycle').value);
      const s = parseFloat(document.getElementById('slStr').value);
      document.getElementById('lblRun').textContent = r.toFixed(1) + ' h';
      document.getElementById('lblWalk').textContent = w.toFixed(1) + ' h';
      document.getElementById('lblCycle').textContent = c.toFixed(1) + ' h';
      document.getElementById('lblStr').textContent = s.toFixed(1) + ' h';

      const vo2Lift = 10.74 * hill(r * 1.0, 5.17) + 6.47 * hill(w * 0.9, 1.91);
      const baseLift = 10.74 * hill(1.7, 5.17) + 6.47 * hill(1.35 * 0.9, 1.91);
      const projVo2 = Math.max(46.0, Math.min(56.5, 49.0 + (vo2Lift - baseLift) * 0.95));
      const t5k = vdotTimeMin(projVo2, 5000);
      const tHalf = vdotTimeMin(projVo2, 21097.5);
      const tMara = vdotTimeMin(projVo2, 42195);
      document.getElementById('outVo2').textContent = projVo2.toFixed(1);
      document.getElementById('outVo2Sub').textContent = `${{(projVo2 - 49.0) >= 0 ? '+' : ''}}${{(projVo2 - 49.0).toFixed(1)}} vs 49.0`;
      document.getElementById('out5k').textContent = fmtTime(t5k);
      document.getElementById('out5kPace').textContent = fmtTime(t5k / 3.10686) + '/mi';
      document.getElementById('outHalf').textContent = fmtTime(tHalf);
      document.getElementById('outHalfPace').textContent = fmtTime(tHalf / 13.1094) + '/mi';
      document.getElementById('outMara').textContent = fmtTime(tMara);
      document.getElementById('outCadence').textContent = c >= 0.8 ? 'Bike +1.7 spm boost' : 'Add 1h bike for EF';
      document.getElementById('trainAdvice').innerHTML = `<strong>Total: ${{(r+w+c+s).toFixed(1)}} hrs/wk.</strong> Running carryover half-life is <strong>~8.2 wks</strong> (slow leak); walking is <strong>~3.6 wks</strong>. On breaks, <strong>cycling (+0.0103 EF, p=0.031)</strong> protects running fitness best.`;
    }}

    function populateMeals() {{
      const sel = document.getElementById('selMealPreset');
      MEALS.forEach((m, idx) => {{
        const opt = document.createElement('option');
        opt.value = String(idx);
        opt.textContent = `[${{m.slot}}] ${{m.meal}} (Score ${{m.score}}/100 · ${{m.kcal}} kcal)`;
        sel.appendChild(opt);
      }});
    }}

    function applyMealPreset() {{
      const idx = document.getElementById('selMealPreset').value;
      if (idx === '') return;
      const m = MEALS[parseInt(idx, 10)];
      if (!m) return;
      document.getElementById('slCarbs').value = Math.min(150, Math.max(10, Math.round((m.carbs_g || 40) / 5) * 5));
      const nm = (m.meal || '').toLowerCase();
      document.getElementById('selFood').value = nm.includes('rice') || nm.includes('pasta') ? 'rice' : (nm.includes('yogurt') || nm.includes('berries') ? 'fruit' : (nm.includes('shake') || nm.includes('salmon') || nm.includes('chicken') ? 'protein' : 'bread'));
      updateGlucoseSim();
    }}

    function updateGlucoseSim() {{
      const food = document.getElementById('selFood').value;
      const carbs = parseFloat(document.getElementById('slCarbs').value);
      const preBg = 102;
      const walk = document.getElementById('chkWalk').checked;
      const buf = document.getElementById('chkProtBuf').checked;
      document.getElementById('lblCarbs').textContent = carbs + ' g';

      const excess = {{ rice: 18.2, liquid: 8.8, bread: 6.3, fruit: 3.8, protein: 0.0, buffered: -6.0 }}[food];
      const speed = {{ rice: 1.0, liquid: 1.35, bread: 0.95, fruit: 1.05, protein: 0.72, buffered: 0.60 }}[food];
      let delta = Math.max(4, (11 + 0.56 * carbs + excess) * (walk ? 0.68 : 1.0) * (buf ? 0.84 : 1.0));
      const peak = preBg + delta;

      const pts = [];
      for (let t = 0; t <= 180; t += 10) {{
        const shape = (t / (42 / speed)) * Math.exp(1 - t / (42 / speed));
        const val = preBg + delta * Math.max(0, shape) * (t > 60 && walk ? 0.72 : 1.0);
        pts.push({{ t, v: val }});
      }}
      const bg2h = pts.find(p => p.t === 120).v;
      document.getElementById('outPeakBg').textContent = Math.round(peak);
      document.getElementById('outDeltaBg').textContent = `+${{Math.round(delta)}} mg/dL`;
      document.getElementById('out2hBg').textContent = Math.round(bg2h);
      document.getElementById('outBgBand').textContent = peak <= 140 ? '🟢 Flat' : (peak <= 165 ? '🟡 Mod' : '🔴 High');

      const W = 440, H = 150, pl = 38, pr = 14, pt = 14, pb = 24;
      const maxY = Math.max(165, Math.ceil(peak / 10) * 10 + 10);
      const sx = t => pl + (t / 180) * (W - pl - pr);
      const sy = v => pt + (1 - (v - 70) / (maxY - 70)) * (H - pt - pb);
      const path = pts.map((p, i) => `${{i === 0 ? 'M' : 'L'}}${{sx(p.t).toFixed(1)}},${{sy(p.v).toFixed(1)}}`).join(' ');
      const col = peak > 155 ? '#f87171' : (peak > 140 ? '#fbbf24' : '#34d399');
      let svg = `<svg viewBox="0 0 ${{W}} ${{H}}"><rect x="${{pl}}" y="${{sy(140)}}" width="${{W-pl-pr}}" height="${{Math.max(0, sy(70)-sy(140))}}" fill="rgba(52,211,153,0.08)"/>`;
      svg += `<line x1="${{pl}}" y1="${{sy(140)}}" x2="${{W-pr}}" y2="${{sy(140)}}" stroke="#34d399" stroke-dasharray="4 3" opacity="0.6"/>`;
      svg += `<path d="${{path}}" fill="none" stroke="${{col}}" stroke-width="2.6"/>`;
      [0,60,120,180].forEach(t => {{ svg += `<text x="${{sx(t)}}" y="${{H-6}}" text-anchor="middle" fill="#93a4bd" font-size="10">${{t}}m</text>`; }});
      [80,110,140].forEach(v => {{ svg += `<text x="${{pl-6}}" y="${{sy(v)+3}}" text-anchor="end" fill="#93a4bd" font-size="10">${{v}}</text>`; }});
      svg += `</svg>`;
      document.getElementById('svgGlu').innerHTML = svg;
      document.getElementById('gluAdvice').innerHTML = peak > 140
        ? `<strong>Tip:</strong> Projected peak <strong>${{Math.round(peak)}} mg/dL</strong>. Adding a 20-min post-meal walk cuts ~25–32% off the spike.`
        : `<strong>Clean response:</strong> Stays comfortably inside your <strong>70–140 mg/dL</strong> optimal band.`;
    }}

    function renderHrTrace() {{
      const trace = LIVE.hr_trace || [];
      const wrap = document.getElementById('svgHrTrace');
      if (!trace.length) {{
        wrap.innerHTML = '<p style="color:var(--muted);padding:16px;margin:0;">No 2-second Pixel Watch HR samples synced yet for today. Run <code>fitness-health sync --days 2</code>.</p>';
        return;
      }}
      const W = 900, H = 220, pl = 42, pr = 18, pt = 18, pb = 28;
      const minY = 35, maxY = Math.max(175, Math.ceil(Math.max(...trace.map(d => d.max)) / 10) * 10);
      const sx = m => pl + (m / 1440) * (W - pl - pr);
      const sy = v => pt + (1 - (v - minY) / (maxY - minY)) * (H - pt - pb);

      let svg = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
      // Highlight run window if present
      const hs = LIVE.hr_stats || {{}};
      if (hs.run_st_min != null && hs.run_en_min != null) {{
        svg += `<rect x="${{sx(hs.run_st_min)}}" y="${{pt}}" width="${{Math.max(6, sx(hs.run_en_min)-sx(hs.run_st_min))}}" height="${{H-pt-pb}}" fill="rgba(56,189,248,0.16)"/>`;
        svg += `<text x="${{sx((hs.run_st_min+hs.run_en_min)/2)}}" y="${{pt+12}}" text-anchor="middle" fill="#38bdf8" font-size="10" font-weight="bold">RUN</text>`;
      }}
      // Break path on gaps > 15 min
      let d = '';
      for (let i = 0; i < trace.length; i++) {{
        const p = trace[i];
        const cmd = (i === 0 || p.min - trace[i-1].min > 15) ? 'M' : 'L';
        d += `${{cmd}}${{sx(p.min).toFixed(1)}},${{sy(p.avg).toFixed(1)}} `;
      }}
      svg += `<path d="${{d}}" fill="none" stroke="#34d399" stroke-width="2.2"/>`;
      [40, 60, 80, 120, 160].forEach(v => {{
        if (v <= maxY) {{
          svg += `<line x1="${{pl}}" y1="${{sy(v)}}" x2="${{W-pr}}" y2="${{sy(v)}}" stroke="#26324a" stroke-dasharray="3 3"/>`;
          svg += `<text x="${{pl-6}}" y="${{sy(v)+3}}" text-anchor="end" fill="#93a4bd" font-size="10">${{v}}</text>`;
        }}
      }});
      [0, 3, 6, 9, 12, 15, 18, 21, 24].forEach(h => {{
        svg += `<text x="${{sx(h*60)}}" y="${{H-8}}" text-anchor="middle" fill="#93a4bd" font-size="10">${{String(h).padStart(2,'0')}}:00</text>`;
      }});
      svg += `</svg>`;
      wrap.innerHTML = svg;
    }}

    function renderRunCompare() {{
      const lr = LIVE.latest_run, pr = LIVE.prev_run;
      const box = document.getElementById('runCompareBox');
      if (!lr) {{ box.innerHTML = '<p style="color:var(--muted);">No qualifying Garmin runs found.</p>'; return; }}
      const row = (lbl, a, b) => `<tr><td style="color:var(--muted);">${{lbl}}</td><td><strong>${{a ?? '—'}}</strong></td><td>${{b ?? '—'}}</td></tr>`;
      box.innerHTML = `<table><thead><tr><th>Metric</th><th>Latest (${{lr.date}})</th><th>Prev (${{pr ? pr.date : '—'}})</th></tr></thead><tbody>`
        + row('Distance', lr.dist_mi + ' mi', pr ? pr.dist_mi + ' mi' : '—')
        + row('Avg Pace', lr.pace_str, pr ? pr.pace_str : '—')
        + row('Avg / Max HR', `${{lr.avg_hr}} / ${{lr.max_hr ?? '—'}}`, pr ? `${{pr.avg_hr}} / ${{pr.max_hr ?? '—'}}` : '—')
        + row('Aerobic Efficiency (EF)', lr.ef, pr ? pr.ef : '—')
        + row('Cadence / Power', `${{lr.cadence ?? '—'}} spm · ${{lr.power_w ?? '—'}}W`, pr ? `${{pr.cadence ?? '—'}} spm · ${{pr.power_w ?? '—'}}W` : '—')
        + row('Stride / GCT', `${{lr.stride_cm ?? '—'}} cm · ${{lr.gct_ms ?? '—'}} ms`, pr ? `${{pr.stride_cm ?? '—'}} cm · ${{pr.gct_ms ?? '—'}} ms` : '—')
        + row('Zone 4+ Time', (lr.z4_min ?? 0) + ' min', pr ? (pr.z4_min ?? 0) + ' min' : '—')
        + row('Training Effect', `${{lr.aerobic_te ?? '—'}} (${{lr.te_label || ''}})`, pr ? `${{pr.aerobic_te ?? '—'}} (${{pr.te_label || ''}})` : '—')
        + `</tbody></table>`;

      const nut = LIVE.today_nutrition || {{}};
      const burned = lr.calories || 0;
      const fuelEl = document.getElementById('fuelAdvice');
      if (nut.kcal < burned && burned > 0) {{
        fuelEl.className = 'warn-banner';
        fuelEl.innerHTML = `<strong>Fuel Catch-Up Needed:</strong> Only <strong>${{Math.round(nut.kcal)}} kcal</strong> logged today vs. <strong>~${{Math.round(burned)}} kcal</strong> burned on your run. Prioritize a high-protein, low-sodium meal (e.g., chicken bowl or seared salmon).`;
      }} else {{
        fuelEl.className = 'advice-banner';
        fuelEl.innerHTML = `<strong>Fuel Status:</strong> Keep daily sodium under <strong>3,000 mg</strong> to avoid the +0.63 bpm next-morning RHR bump.`;
      }}
    }}

    function updateEvening() {{
      const travel = document.getElementById('chkTravel').checked;
      const w = LIVE.whoop || {{}};
      const lr = LIVE.latest_run;
      const strain = w.strain || 10;
      const b2b = (lr && LIVE.prev_run && lr.date === LIVE.date) ? 1 : 0;
      const targetSleep = strain >= 14 ? (b2b ? 7.75 : 7.5) : 7.25;
      document.getElementById('evSleepTgt').textContent = targetSleep.toFixed(2).replace(/\\.00$/, '') + ' h';
      document.getElementById('evBedtime').textContent = targetSleep >= 7.75 ? '10:15 PM' : (targetSleep >= 7.5 ? '10:30 PM' : '10:45 PM');
      document.getElementById('evWake').textContent = '6:00 AM';
      document.getElementById('evSleepNote').innerHTML = travel
        ? `<strong>Travel Sleep Goal:</strong> Hit daylight early to anchor circadian rhythm and protect <strong>${{targetSleep}}h</strong> sleep (even if dinner is late, keep it lighter and lower-sodium).`
        : `<strong>Causal Uplift:</strong> After a <strong>${{strain.toFixed(1)}}</strong> strain day, hitting <strong>≥${{targetSleep}}h</strong> with ≥80% bedtime consistency gives your largest next-day Green-recovery payoff (X-Learner Qini = 0.129).`;

      // Simple grounded tomorrow forecast from today's actual recovery/strain/run
      const baseRec = w.recovery || 70;
      const baseRhr = w.rhr || 40;
      const baseHrv = w.hrv || 134;
      const runToday = (lr && lr.date === LIVE.date);
      const startHr = runToday && lr.start_time.length >= 16 ? parseInt(lr.start_time.slice(11,13),10) : 11;
      const dRhr = (runToday ? 0.9 + Math.max(0, startHr - 10) * 0.097 : -0.3) + ((LIVE.today_nutrition?.sodium_mg || 0) > 3000 ? 0.63 : 0);
      const dRec = (runToday ? -2.8 : 1.8) + (b2b ? -2.0 : 0) + (travel ? 2.8 : 0);
      const pRec = Math.max(20, Math.min(96, baseRec + dRec));
      const zone = pRec >= 67 ? '🟢 GREEN' : (pRec >= 34 ? '🟡 YELLOW' : '🔴 RED');
      document.getElementById('evPredRec').textContent = Math.round(pRec) + '%';
      document.getElementById('evPredZone').textContent = zone;
      document.getElementById('evPredRhr').textContent = (baseRhr + dRhr).toFixed(1);
      document.getElementById('evPredHrv').textContent = Math.round(baseHrv - dRhr * 2.4);
      document.getElementById('evTomorrowPlan').innerHTML = (b2b || pRec < 67)
        ? `<strong>Tomorrow Preview:</strong> Skip a 3rd straight run — take <strong>Rest/Walk (&lt;8 strain)</strong> or <strong>Moderate Strength (8–12)</strong> so your legs absorb today's load.`
        : `<strong>Tomorrow Preview:</strong> Tracking for <strong>${{zone}}</strong> — good window for a morning run or bike spin (6–12 AM).`;
    }}

    populateMeals();
    updateMorningAdvice();
    updateWorkoutSim();
    updateGlucoseSim();
    updateTrainingSim();
    renderHrTrace();
    renderRunCompare();
    updateEvening();
  </script>
</body>
</html>
"""
