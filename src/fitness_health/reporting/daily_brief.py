#!/usr/bin/env python3
"""Generate a rich, chart-backed Daily Health Brief (Markdown, HTML, and Gmail-ready multipart email)."""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import argparse
import json
import os
import sqlite3
from datetime import datetime, timedelta
from email.message import EmailMessage
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DB_PATH = get_db_path()
BRIEF_MD_PATH = os.environ.get("HEALTH_BRIEF_PATH", str(get_settings().reports_dir / "daily_brief.md"))
BRIEF_HTML_PATH = os.environ.get("HEALTH_BRIEF_HTML_PATH", str(get_settings().reports_dir / "daily_brief.html"))
CHARTS_DIR = os.environ.get("HEALTH_CHARTS_DIR", str(get_settings().reports_dir / "figures" / "daily_brief"))


def fmt_pace(pace_min_per_mi: Optional[float]) -> str:
    if not pace_min_per_mi or pace_min_per_mi <= 0:
        return "—"
    mins = int(pace_min_per_mi)
    secs = int(round((pace_min_per_mi - mins) * 60))
    if secs == 60:
        mins += 1
        secs = 0
    return f"{mins}:{secs:02d}/mi"


def _dedup_activities(rows: List[sqlite3.Row]) -> List[sqlite3.Row]:
    """Keep all Garmin activities; skip Whoop activities on dates where Garmin logged the same modality."""
    garmin_keys = set()
    for r in rows:
        if r["source"] == "garmin":
            atype = (r["activity_type"] or "").lower()
            if "run" in atype:
                garmin_keys.add((r["date"], "run"))
            elif "cycl" in atype or "bik" in atype:
                garmin_keys.add((r["date"], "cycle"))
            elif "walk" in atype:
                garmin_keys.add((r["date"], "walk"))

    out = []
    for r in rows:
        if r["source"] == "whoop":
            atype = (r["activity_type"] or "").lower()
            if "run" in atype and (r["date"], "run") in garmin_keys:
                continue
            if ("cycl" in atype or "bik" in atype) and (r["date"], "cycle") in garmin_keys:
                continue
            if "walk" in atype and (r["date"], "walk") in garmin_keys:
                continue
        out.append(r)
    return out


def _modality(activity_type: Optional[str]) -> str:
    t = (activity_type or "").lower()
    if "run" in t:
        return "Running"
    if "strength" in t or "weight" in t or "functional" in t:
        return "Strength"
    if "cycl" in t or "bik" in t:
        return "Cycling"
    if "walk" in t or "hik" in t:
        return "Walking"
    return "Other"


def make_charts(conn: sqlite3.Connection, charts_dir: str) -> Dict[str, str]:
    os.makedirs(charts_dir, exist_ok=True)
    paths: Dict[str, str] = {}

    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.size": 9,
    })

    # 1. 30-day Readiness, HRV & RHR
    w_rows = conn.execute(
        """
        SELECT date, recovery_score, recovery_zone, hrv_rmssd_ms, rhr_bpm
        FROM daily_whoop
        WHERE recovery_score IS NOT NULL
        ORDER BY date DESC LIMIT 30
        """
    ).fetchall()
    w_rows = list(reversed(w_rows))
    if w_rows:
        dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in w_rows]
        recs = [r["recovery_score"] for r in w_rows]
        hrvs = [r["hrv_rmssd_ms"] for r in w_rows]
        rhrs = [r["rhr_bpm"] for r in w_rows]
        colors = [
            "#16a34a" if (z == "green") else ("#eab308" if z == "yellow" else "#dc2626")
            for z in [r["recovery_zone"] for r in w_rows]
        ]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
        ax1.bar(dates, recs, color=colors, width=0.72, alpha=0.9)
        ax1.axhline(67, color="#16a34a", linestyle=":", linewidth=1, alpha=0.7)
        ax1.axhline(34, color="#dc2626", linestyle=":", linewidth=1, alpha=0.7)
        ax1.set_ylim(0, 105)
        ax1.set_ylabel("Recovery %")
        ax1.set_title("30-Day WHOOP Readiness, HRV & RHR", fontweight="bold", pad=8)

        ax2.plot(dates, hrvs, color="#2563eb", marker="o", markersize=3.5, linewidth=1.8, label="HRV (ms)")
        ax2.set_ylabel("HRV (ms)", color="#2563eb")
        ax2.tick_params(axis="y", labelcolor="#2563eb")
        ax2b = ax2.twinx()
        ax2b.plot(dates, rhrs, color="#ef4444", marker="s", markersize=3, linewidth=1.5, linestyle="--", label="RHR (bpm)")
        ax2b.set_ylabel("RHR (bpm)", color="#ef4444")
        ax2b.tick_params(axis="y", labelcolor="#ef4444")
        ax2b.grid(False)

        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        fig.autofmt_xdate(rotation=30)
        fig.tight_layout()
        p1 = os.path.join(charts_dir, "readiness_30d.png")
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        paths["readiness"] = p1

    # 2. 12-week Deduplicated Training Load (minutes by modality)
    all_acts = conn.execute(
        """
        SELECT date, source, activity_type, duration_min
        FROM activities
        WHERE date >= date('now', '-84 days') AND duration_min IS NOT NULL
        ORDER BY date ASC
        """
    ).fetchall()
    dedup = _dedup_activities(all_acts)
    if dedup:
        weekly: Dict[str, Dict[str, float]] = {}
        for r in dedup:
            dt = datetime.strptime(r["date"], "%Y-%m-%d")
            wk = (dt - timedelta(days=dt.weekday())).strftime("%Y-%m-%d")
            mod = _modality(r["activity_type"])
            weekly.setdefault(wk, {"Running": 0, "Strength": 0, "Cycling": 0, "Walking": 0, "Other": 0})
            weekly[wk][mod] += (r["duration_min"] or 0)

        wks = sorted(weekly.keys())
        x = range(len(wks))
        mod_colors = [
            ("Running", "#2563eb"),
            ("Strength", "#7c3aed"),
            ("Cycling", "#0d9488"),
            ("Walking", "#f59e0b"),
            ("Other", "#64748b"),
        ]
        fig, ax = plt.subplots(figsize=(8.5, 3.6))
        bottom = [0.0] * len(wks)
        for mod, col in mod_colors:
            vals = [weekly[w][mod] for w in wks]
            if sum(vals) > 0:
                ax.bar(x, vals, bottom=bottom, label=mod, color=col, width=0.68, alpha=0.9)
                bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_xticks(list(x))
        ax.set_xticklabels([w[5:] for w in wks], rotation=30)
        ax.set_ylabel("Minutes / Week")
        ax.set_title("12-Week Training Volume (Deduplicated Garmin + WHOOP)", fontweight="bold", pad=8)
        ax.legend(loc="upper left", ncol=5, frameon=True, fontsize=8)
        fig.tight_layout()
        p2 = os.path.join(charts_dir, "training_load_12w.png")
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        paths["training"] = p2

    # 3. 14-Day Sleep Architecture
    s_rows = conn.execute(
        """
        SELECT date, deep_min, rem_min, light_min, restorative_sleep_pct
        FROM daily_whoop
        WHERE sleep_duration_min IS NOT NULL
        ORDER BY date DESC LIMIT 14
        """
    ).fetchall()
    s_rows = list(reversed(s_rows))
    if s_rows:
        dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in s_rows]
        deep = [(r["deep_min"] or 0) / 60.0 for r in s_rows]
        rem = [(r["rem_min"] or 0) / 60.0 for r in s_rows]
        light = [(r["light_min"] or 0) / 60.0 for r in s_rows]
        rest_pct = [r["restorative_sleep_pct"] or 0 for r in s_rows]

        fig, ax = plt.subplots(figsize=(8.5, 3.6))
        ax.bar(dates, deep, label="Deep", color="#1e3a8a", width=0.68)
        ax.bar(dates, rem, bottom=deep, label="REM", color="#3b82f6", width=0.68)
        top_dr = [d + r for d, r in zip(deep, rem)]
        ax.bar(dates, light, bottom=top_dr, label="Light", color="#93c5fd", width=0.68)
        ax.axhline(7.5, color="#475569", linestyle=":", linewidth=1, label="7.5h Target")
        ax.set_ylabel("Hours")
        ax.set_title("14-Day Sleep Architecture & Restorative %", fontweight="bold", pad=8)
        ax.legend(loc="upper left", ncol=4, fontsize=8)

        ax2 = ax.twinx()
        ax2.plot(dates, rest_pct, color="#10b981", marker="o", markersize=3.5, linewidth=1.6, label="Restorative %")
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("Restorative %", color="#10b981")
        ax2.tick_params(axis="y", labelcolor="#10b981")
        ax2.grid(False)

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        fig.autofmt_xdate(rotation=30)
        fig.tight_layout()
        p3 = os.path.join(charts_dir, "sleep_14d.png")
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        paths["sleep"] = p3

    return paths


def gather_metrics(conn: sqlite3.Connection) -> Dict[str, Any]:
    data: Dict[str, Any] = {}

    whoop_latest = conn.execute(
        "SELECT * FROM daily_whoop WHERE recovery_score IS NOT NULL ORDER BY date DESC LIMIT 1"
    ).fetchone()
    whoop_30 = conn.execute(
        "SELECT * FROM daily_whoop WHERE recovery_score IS NOT NULL ORDER BY date DESC LIMIT 30"
    ).fetchall()
    data["whoop_latest"] = whoop_latest

    # 30d baselines & 2-marker immune radar
    if whoop_latest and whoop_30:
        rhrs = [r["rhr_bpm"] for r in whoop_30 if r["rhr_bpm"] is not None]
        hrvs = [r["hrv_rmssd_ms"] for r in whoop_30 if r["hrv_rmssd_ms"] is not None]
        temps = [r["skin_temp_c"] for r in whoop_30 if r["skin_temp_c"] is not None]
        resps = [r["respiratory_rate"] for r in whoop_30 if r["respiratory_rate"] is not None]
        rests = [r["restorative_sleep_pct"] for r in whoop_30 if r["restorative_sleep_pct"] is not None]
        sleeps = [r["sleep_duration_min"] for r in whoop_30 if r["sleep_duration_min"] is not None]

        med_rhr = median(rhrs) if rhrs else None
        med_hrv = median(hrvs) if hrvs else None
        med_temp = median(temps) if temps else None
        med_resp = median(resps) if resps else None

        flags = []
        if med_rhr and whoop_latest["rhr_bpm"] and (whoop_latest["rhr_bpm"] - med_rhr) >= 3.0:
            flags.append(f"RHR +{whoop_latest['rhr_bpm'] - med_rhr:.1f} bpm")
        if med_temp and whoop_latest["skin_temp_c"] and (whoop_latest["skin_temp_c"] - med_temp) >= 0.3:
            flags.append(f"Skin Temp +{whoop_latest['skin_temp_c'] - med_temp:.2f} °C")
        if med_resp and whoop_latest["respiratory_rate"] and (whoop_latest["respiratory_rate"] - med_resp) >= 1.0:
            flags.append(f"Resp +{whoop_latest['respiratory_rate'] - med_resp:.1f} br/min")
        if whoop_latest["spo2_pct"] and whoop_latest["spo2_pct"] < 95.0:
            flags.append(f"SpO2 {whoop_latest['spo2_pct']:.1f}%")

        data["baselines"] = {
            "med_rhr": med_rhr,
            "med_hrv": med_hrv,
            "avg_sleep_hrs": round((sum(sleeps) / len(sleeps)) / 60.0, 2) if sleeps else None,
            "avg_rest_pct": round(sum(rests) / len(rests), 1) if rests else None,
            "immune_flags": flags,
        }

    # Latest Garmin runs & LT1 estimate
    runs = conn.execute(
        """
        SELECT date, name, distance_km, duration_min, avg_pace_min_per_mi, avg_hr, avg_power_w, avg_cadence_spm, elevation_gain_m
        FROM activities
        WHERE source='garmin' AND activity_type='running'
        ORDER BY date DESC LIMIT 10
        """
    ).fetchall()
    data["recent_runs"] = runs
    lt1_runs = [r for r in runs if r["avg_hr"] and 142 <= r["avg_hr"] <= 156 and r["avg_pace_min_per_mi"]]
    if lt1_runs:
        data["lt1_pace"] = sum(r["avg_pace_min_per_mi"] for r in lt1_runs) / len(lt1_runs)
    elif runs:
        # Estimate ~35 sec/mi slower than ~162 bpm runs
        r0 = runs[0]
        data["lt1_pace"] = (r0["avg_pace_min_per_mi"] or 9.3) + (0.6 if (r0["avg_hr"] or 160) > 156 else 0.0)

    # Last 7 days & 2026 YTD deduplicated training
    acts_7d = _dedup_activities(conn.execute(
        "SELECT * FROM activities WHERE date >= date('now', '-7 days') ORDER BY date DESC, start_time DESC"
    ).fetchall())
    acts_ytd = _dedup_activities(conn.execute(
        "SELECT * FROM activities WHERE date >= '2026-01-01'"
    ).fetchall())
    data["acts_7d"] = acts_7d
    ytd_summary: Dict[str, Dict[str, float]] = {}
    for a in acts_ytd:
        m = _modality(a["activity_type"])
        ytd_summary.setdefault(m, {"count": 0, "min": 0.0, "mi": 0.0})
        ytd_summary[m]["count"] += 1
        ytd_summary[m]["min"] += (a["duration_min"] or 0.0)
        ytd_summary[m]["mi"] += (a["distance_km"] or 0.0) * 0.621371
    data["ytd_summary"] = ytd_summary

    # Google Health / Pixel Watch 4
    data["google_latest"] = conn.execute(
        "SELECT * FROM daily_google WHERE pixel_rhr IS NOT NULL ORDER BY date DESC LIMIT 1"
    ).fetchone()
    g_30 = conn.execute(
        "SELECT AVG(steps) AS avg_steps, MAX(vo2_max) AS vo2 FROM daily_google WHERE date >= date('now', '-30 days')"
    ).fetchone()
    g_vo2 = conn.execute("SELECT vo2_max, date FROM daily_google WHERE vo2_max IS NOT NULL ORDER BY date DESC LIMIT 1").fetchone()
    data["google_avg_steps"] = round(g_30["avg_steps"]) if g_30 and g_30["avg_steps"] else None
    data["google_vo2"] = g_vo2

    # Macroscope nutrition summary + after-8pm recovery impact
    nut_days = conn.execute(
        """
        SELECT
            COUNT(*) AS days,
            ROUND(AVG(kcal), 0) AS avg_kcal,
            ROUND(AVG(pro), 1) AS avg_pro,
            ROUND(AVG(sod), 0) AS avg_sod,
            ROUND(AVG(fib), 1) AS avg_fib
        FROM (
            SELECT date, SUM(calories) AS kcal, SUM(protein_g) AS pro, SUM(sodium_mg) AS sod, SUM(fiber_g) AS fib
            FROM nutrition_logs WHERE source='macroscope'
            GROUP BY date
        )
        """
    ).fetchone()
    late_impact = conn.execute(
        """
        SELECT n.has_late, COUNT(*) AS n_days, ROUND(AVG(w.recovery_score), 1) AS rec, ROUND(AVG(w.hrv_rmssd_ms), 1) AS hrv, ROUND(AVG(w.rhr_bpm), 1) AS rhr
        FROM (SELECT date, MAX(is_after_8pm) AS has_late FROM nutrition_logs WHERE source='macroscope' GROUP BY date) n
        JOIN daily_whoop w ON w.date = date(n.date, '+1 day')
        WHERE w.recovery_score IS NOT NULL
        GROUP BY n.has_late
        """
    ).fetchall()
    data["nut_days"] = nut_days
    data["late_impact"] = {r["has_late"]: dict(r) for r in late_impact}

    return data


def build_brief(db_path: str = DB_PATH) -> Tuple[str, str, Dict[str, str]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        charts = make_charts(conn, CHARTS_DIR)
        m = gather_metrics(conn)
    finally:
        conn.close()

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    w = m.get("whoop_latest")
    b = m.get("baselines", {})

    if w:
        rec = w["recovery_score"]
        zone = (w["recovery_zone"] or "").upper()
        if rec >= 67:
            budget = "GREEN — Cleared for high strain / quality run or heavy lift (14+ OK)"
            zone_bg, zone_fg = "#dcfce7", "#166534"
        elif rec >= 34:
            budget = "YELLOW — Cap strain < 14.0 (or 8–12 active recovery)"
            zone_bg, zone_fg = "#fef9c3", "#854d0e"
        else:
            budget = "RED — Prioritize rest & mobility (< 8.0 strain)"
            zone_bg, zone_fg = "#fee2e2", "#991b1b"
        sleep_hrs = round((w["sleep_duration_min"] or 0) / 60.0, 2)
    else:
        rec, zone, budget, zone_bg, zone_fg, sleep_hrs = 0, "N/A", "No Whoop data", "#f1f5f9", "#334155", 0

    flags = b.get("immune_flags", [])
    immune_status = f"ALERT ({len(flags)} markers: {', '.join(flags)})" if len(flags) >= 2 else (
        f"Watch ({flags[0]})" if len(flags) == 1 else "All Clear (0/4 markers elevated)"
    )

    # Markdown output
    md = [
        f"# Daily Health Brief — {datetime.now().strftime('%B %d, %Y')}",
        f"*Generated {now_str} | Sources: Garmin Personal API, WHOOP v2, Google Health (Pixel Watch 4), Macroscope*",
        "",
        "## 1. Morning Coach & Readiness",
        f"- **WHOOP Recovery ({w['date'] if w else 'N/A'}):** **{rec:.0f}% ({zone})** — {budget}",
        f"- **RHR / HRV:** `{w['rhr_bpm']}` bpm (30d med `{b.get('med_rhr')}`) | `{w['hrv_rmssd_ms']:.1f}` ms (30d med `{b.get('med_hrv'):.1f}`)" if w and b.get("med_hrv") else "",
        f"- **Immune Radar (2-Marker Rule):** {immune_status}",
        f"- **Sleep DNA:** `{sleep_hrs}` hrs (`{w['restorative_sleep_pct']}%` restorative vs `{b.get('avg_rest_pct')}%` 30d avg; efficiency `{w['sleep_efficiency_pct']:.0f}%`)" if w else "",
        "",
        "![30-Day Readiness](charts/readiness_30d.png)",
        "",
        "## 2. Running & Cardio Telemetry (Garmin)",
        f"- **Target LT1 Pace (145–152 bpm):** ~`{fmt_pace(m.get('lt1_pace'))}`",
    ]
    for r in m.get("recent_runs", [])[:3]:
        mi = (r["distance_km"] or 0) * 0.621371
        md.append(f"- `{r['date']}` **{r['name'] or 'Run'}** — `{mi:.2f} mi` @ `{fmt_pace(r['avg_pace_min_per_mi'])}` | `{r['avg_hr']:.0f}` bpm | `{r['avg_power_w'] or '—'}` W | `{r['avg_cadence_spm']:.0f}` spm" if r["avg_cadence_spm"] else f"- `{r['date']}` **{r['name'] or 'Run'}** — `{mi:.2f} mi` @ `{fmt_pace(r['avg_pace_min_per_mi'])}`")

    md += ["", "## 3. Training Load (Last 7 Days & 2026 YTD Deduplicated)"]
    for a in m.get("acts_7d", [])[:8]:
        mi_str = f"{(a['distance_km'] or 0)*0.621371:.2f} mi, " if a["distance_km"] else ""
        md.append(f"- `{a['date']}` [{a['source']}] **{_modality(a['activity_type'])}** ({mi_str}{a['duration_min']:.0f} min, {a['avg_hr'] or '—'} bpm)")
    md += ["", "![12-Week Training Load](charts/training_load_12w.png)", ""]

    g = m.get("google_latest")
    md += [
        "## 4. Pixel Watch 4 & Sleep Architecture",
        f"- **Latest Pixel Watch ({g['date']}):** `{g['steps']:,}` steps (30d avg `{m.get('google_avg_steps'):,}`) | RHR `{g['pixel_rhr']}` bpm | HRV `{g['pixel_hrv_ms']}` ms | Resp `{g['pixel_resp_rate']}`" if g else "- No Google Health data",
        f"- **Pixel VO2 Max:** `{m['google_vo2']['vo2_max']}` (as of `{m['google_vo2']['date']}`)" if m.get("google_vo2") else "",
        "",
        "![14-Day Sleep](charts/sleep_14d.png)",
        "",
    ]

    nd = m.get("nut_days")
    li = m.get("late_impact", {})
    md += [
        "## 5. Nutrition DNA (Macroscope)",
        f"- **Logged-Day Averages ({nd['days']} days):** `{nd['avg_kcal']:.0f}` kcal | **{nd['avg_pro']} g** protein (target 135–160 g) | `{nd['avg_sod']:.0f}` mg sodium | `{nd['avg_fib']}` g fiber" if nd and nd["days"] else "- No nutrition logs",
    ]
    if 0 in li and 1 in li:
        md.append(f"- **After-8pm Meal Impact:** Next-day RHR `{li[1]['rhr']}` vs `{li[0]['rhr']}` bpm; HRV `{li[1]['hrv']}` vs `{li[0]['hrv']}` ms")

    md_text = "\n".join([line for line in md if line is not None]) + "\n"

    # Build clean HTML (works both standalone and in Gmail with cid: images)
    runs_html = "".join(
        f"<tr><td>{r['date']}</td><td>{r['name'] or 'Run'}</td><td>{(r['distance_km'] or 0)*0.621371:.2f} mi</td>"
        f"<td>{fmt_pace(r['avg_pace_min_per_mi'])}</td><td>{r['avg_hr'] or '—'} bpm</td><td>{r['avg_power_w'] or '—'} W</td></tr>"
        for r in m.get("recent_runs", [])[:4]
    )
    ytd_rows = "".join(
        f"<tr><td><b>{k}</b></td><td>{int(v['count'])}</td><td>{v['min']/60.0:.1f} hrs</td><td>{v['mi']:.1f} mi</td></tr>"
        for k, v in sorted(m.get("ytd_summary", {}).items(), key=lambda kv: -kv[1]["min"])
    )

    html = f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background:#f1f5f9; color:#0f172a; margin:0; padding:20px; }}
.card {{ max-width:740px; margin:0 auto; background:#ffffff; border-radius:12px; padding:24px; box-shadow:0 2px 8px rgba(15,23,42,0.06); }}
.badge {{ display:inline-block; padding:6px 12px; border-radius:999px; font-weight:700; font-size:13px; background:{zone_bg}; color:{zone_fg}; }}
.grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:16px 0; }}
.kpi {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; }}
.kpi .label {{ font-size:11px; text-transform:uppercase; color:#64748b; letter-spacing:0.04em; }}
.kpi .val {{ font-size:20px; font-weight:700; margin-top:4px; }}
.kpi .sub {{ font-size:12px; color:#475569; margin-top:2px; }}
h2 {{ font-size:16px; margin:24px 0 10px; border-bottom:1px solid #e2e8f0; padding-bottom:6px; color:#1e293b; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }}
th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid #f1f5f9; }}
th {{ color:#64748b; font-weight:600; font-size:12px; }}
img {{ width:100%; height:auto; border-radius:8px; border:1px solid #e2e8f0; margin-top:10px; }}
</style></head>
<body><div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
    <div>
      <h1 style="margin:0;font-size:22px;">Daily Health Brief</h1>
      <div style="color:#64748b;font-size:13px;margin-top:2px;">{datetime.now().strftime('%A, %B %d, %Y')} • Garmin + WHOOP + Pixel Watch 4 + Macroscope</div>
    </div>
    <span class="badge">{rec:.0f}% {zone}</span>
  </div>
  <div style="margin-top:12px;padding:10px 14px;background:{zone_bg};color:{zone_fg};border-radius:8px;font-size:13px;font-weight:600;">
    Daily Coach: {budget} &nbsp;|&nbsp; Immune Radar: {immune_status}
  </div>

  <div class="grid">
    <div class="kpi"><div class="label">WHOOP HRV / RHR</div><div class="val">{w['hrv_rmssd_ms']:.0f} ms / {w['rhr_bpm']:.0f} bpm</div><div class="sub">30d med: {b.get('med_hrv', 0):.0f} ms / {b.get('med_rhr', 0):.0f} bpm</div></div>
    <div class="kpi"><div class="label">Sleep DNA</div><div class="val">{sleep_hrs} hrs</div><div class="sub">{w['restorative_sleep_pct']}% restorative (30d avg {b.get('avg_rest_pct')}%)</div></div>
    <div class="kpi"><div class="label">Target LT1 Pace</div><div class="val">{fmt_pace(m.get('lt1_pace'))}</div><div class="sub">145–152 bpm aerobic ceiling</div></div>
  </div>

  <img src="cid:readiness" alt="30-Day Readiness">

  <h2>Recent Garmin Runs</h2>
  <table><tr><th>Date</th><th>Workout</th><th>Distance</th><th>Pace</th><th>Avg HR</th><th>Power</th></tr>{runs_html}</table>

  <h2>2026 YTD Training Volume (Deduplicated)</h2>
  <table><tr><th>Modality</th><th>Sessions</th><th>Duration</th><th>Distance</th></tr>{ytd_rows}</table>
  <img src="cid:training" alt="12-Week Training Load">

  <h2>Sleep Architecture (14 Days)</h2>
  <img src="cid:sleep" alt="14-Day Sleep Architecture">

  <h2>Pixel Watch 4 &amp; Macroscope Nutrition</h2>
  <div style="font-size:13px;line-height:1.6;color:#334155;">
    <b>Pixel Watch 4 ({g['date'] if g else 'N/A'}):</b> {f"{g['steps']:,}" if g and g['steps'] else '—'} steps (30d avg {f"{m['google_avg_steps']:,}" if m.get('google_avg_steps') else '—'}) • VO2 Max <b>{m['google_vo2']['vo2_max'] if m.get('google_vo2') else '—'}</b><br>
    <b>Macroscope ({nd['days'] if nd else 0} logged days):</b> {nd['avg_kcal']:.0f} kcal/day • <b>{nd['avg_pro']} g protein</b> (target 135–160 g) • {nd['avg_sod']:.0f} mg sodium • {nd['avg_fib']} g fiber
  </div>
</div></body></html>"""

    with open(BRIEF_MD_PATH, "w") as f:
        f.write(md_text)
    with open(BRIEF_HTML_PATH, "w") as f:
        f.write(html)

    briefs_dir = os.path.join(os.path.dirname(BRIEF_MD_PATH), "briefs")
    os.makedirs(briefs_dir, exist_ok=True)
    with open(os.path.join(briefs_dir, f"{datetime.now().strftime('%Y-%m-%d')}.md"), "w") as f:
        f.write(md_text)

    return md_text, html, charts


def send_brief_email(subject: str, md_text: str, html_text: str, charts: Dict[str, str]) -> bool:
    cfg = {}
    cfg_path = str(get_settings().token_dir / "email_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)

    to_email = os.environ.get("HEALTH_EMAIL_TO") or cfg.get("to_email") or os.environ.get("SMTP_USER") or cfg.get("smtp_user") or os.environ.get("GARMIN_EMAIL")
    smtp_pass = os.environ.get("SMTP_PASSWORD", "").replace(" ", "")
    smtp_user = os.environ.get("SMTP_USER") or cfg.get("smtp_user") or os.environ.get("GARMIN_EMAIL")
    if not (to_email and smtp_pass and smtp_user):
        return False

    import smtplib
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = to_email
    msg.set_content(md_text)
    msg.add_alternative(html_text, subtype="html")
    html_part = msg.get_payload()[1]

    for cid, img_path in charts.items():
        if os.path.exists(img_path):
            with open(img_path, "rb") as img_f:
                html_part.add_related(img_f.read(), maintype="image", subtype="png", cid=f"<{cid}>")

    smtp_host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
        server.starttls()
        server.login(smtp_user, smtp_pass)
        server.send_message(msg)
    print(f"Rich HTML brief with {len(charts)} charts emailed via {smtp_host} to {to_email}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-email", action="store_true", help="Skip sending email")
    args = parser.parse_args()

    md_text, html_text, charts = build_brief()
    print(f"Generated {BRIEF_MD_PATH}, {BRIEF_HTML_PATH}, and {len(charts)} charts")
    if not args.no_email:
        subj = f"Daily Health Brief — {datetime.now().strftime('%Y-%m-%d')}"
        send_brief_email(subj, md_text, html_text, charts)
