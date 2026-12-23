# 📋 Daily Readiness & Executive Brief

> Automated daily readiness, training load, nutrition, and multi-wearable trend brief.

- **Updated:** `2026-12-23 13:53 UTC`
- **Modules Succeeded:** `1/1`
- **Interactive HTML Version:** [`daily_brief_report.html`](daily_brief_report.html)
- **Plain-English Data & Methods Guide:** [`GUIDE.md`](GUIDE.md) · [`guide.html`](guide.html)
- **Companion Notebook:** [`01_data_overview_and_physiology.ipynb`](../notebooks/01_data_overview_and_physiology.ipynb)

## Module Execution Summary

| Module | Title | Status | Duration | Charts |
| :--- | :--- | :---: | :---: | :---: |
| `daily_brief` | [Daily Health Brief](#daily-brief) | `success` | 5.4s | 3 |

---

## Daily Health Brief

**Module:** `fitness_health.reporting.daily_brief` | **Status:** `success` | **Duration:** `5.4s`

- **Question:** What is my current readiness, recent training load, sleep trend, and nutrition status today?
- **Data Used:** Latest 7–30 days from WHOOP, Garmin activities, Google Health, and Macroscope nutrition in health.db.
- **How the Model Works:** Deduplicates overlapping Garmin/WHOOP workouts, computes rolling 7d/30d baselines, and generates 3 visual trend charts plus Markdown & HTML briefs.

> **What the Results Mean:** Provides an at-a-glance operational morning briefing showing recovery zone, recent mileage/strain balance, and whether key markers (RHR, HRV, sleep) are above or below your personal baseline.

### Generated Figures

![readiness 30d](figures/reporting/daily_brief__readiness_30d.png)

![sleep 14d](figures/reporting/daily_brief__sleep_14d.png)

![training load 12w](figures/reporting/daily_brief__training_load_12w.png)

<details>
<summary>Supporting technical metrics (1 lines)</summary>

- `Generated /home/antigravity/health-analytics/reports/daily_brief.md, /home/antigravity/health-analytics/reports/daily_brief.html, and 3 charts`

</details>
