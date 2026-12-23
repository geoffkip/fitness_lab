#!/usr/bin/env python3
"""Pull nutrition-log data points from Google Health API v4 into health.db (nutrition_logs)."""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import json
import sqlite3
import sys
import urllib.parse
import pandas as pd

from fitness_health.ingestion.sync_health import _get_google_token, http_get_json

DB_PATH = get_db_path()
def parse_nutrients(nut_list):
    out = {"PROTEIN": 0.0, "DIETARY_FIBER": 0.0, "SUGAR": 0.0, "SODIUM": 0.0}
    for n in nut_list or []:
        k = n.get("nutrient")
        if k in out:
            q = n.get("quantity") or {}
            if "grams" in q and q["grams"] is not None:
                out[k] += float(q["grams"])
            elif "milligrams" in q and q["milligrams"] is not None:
                out[k] += float(q["milligrams"]) / 1000.0
    return out


def main():
    tok = _get_google_token()
    headers = {"Authorization": f"Bearer {tok}", "User-Agent": "health-sync/1.0"}

    pts = []
    page_token = None
    for _ in range(50):
        url = "https://health.googleapis.com/v4/users/me/dataTypes/nutrition-log/dataPoints?pageSize=100"
        if page_token:
            url += f"&pageToken={urllib.parse.quote(page_token)}"
        resp = http_get_json(url, headers)
        batch = resp.get("dataPoints", [])
        if not batch:
            break
        pts.extend(batch)
        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    conn = sqlite3.connect(DB_PATH)
    upserted = 0
    for p in pts:
        dp_id = p.get("name", "").split("/")[-1]
        nl = p.get("nutritionLog") or {}
        iv = nl.get("interval") or {}
        cst = iv.get("civilStartTime") or {}
        d_obj = cst.get("date") or {}
        t_obj = cst.get("time") or {}
        if not d_obj.get("year"):
            continue
        ds = f"{int(d_obj['year']):04d}-{int(d_obj['month']):02d}-{int(d_obj['day']):02d}"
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
        nuts = parse_nutrients(nl.get("nutrients"))
        prot = nuts["PROTEIN"]
        fiber = nuts["DIETARY_FIBER"]
        sugar = nuts["SUGAR"]
        sodium_mg = nuts["SODIUM"] * 1000.0

        row_id = f"google_health:{dp_id}"
        conn.execute("""
            INSERT INTO nutrition_logs
                (id, source, date, logged_at, meal_name, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g, sodium_mg, is_after_8pm, raw_json, updated_at)
            VALUES (?, 'google_health', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(id) DO UPDATE SET
                date=excluded.date, logged_at=excluded.logged_at, meal_name=excluded.meal_name,
                calories=excluded.calories, protein_g=excluded.protein_g, carbs_g=excluded.carbs_g,
                fat_g=excluded.fat_g, fiber_g=excluded.fiber_g, sugar_g=excluded.sugar_g,
                sodium_mg=excluded.sodium_mg, is_after_8pm=excluded.is_after_8pm,
                raw_json=excluded.raw_json, updated_at=datetime('now')
        """, (row_id, ds, logged_at, meal_name, kcal, prot, carbs, fat, fiber, sugar, sodium_mg, is_after_8, json.dumps(p)))
        upserted += 1

    conn.commit()
    print(f"Synced {upserted} Google Health nutrition-log entries.")

    print("\n=== LAST 14 DAYS (GOOGLE HEALTH NUTRITION) ===")
    q_recent = """
        SELECT date, COUNT(*) AS items,
               ROUND(SUM(calories), 0) AS kcal,
               ROUND(SUM(protein_g), 1) AS protein_g,
               ROUND(SUM(carbs_g), 1) AS carbs_g,
               ROUND(SUM(fat_g), 1) AS fat_g,
               ROUND(SUM(fiber_g), 1) AS fiber_g,
               ROUND(SUM(sugar_g), 1) AS sugar_g,
               ROUND(SUM(sodium_mg), 0) AS sodium_mg,
               MAX(is_after_8pm) AS after_8pm
        FROM nutrition_logs
        WHERE source='google_health'
        GROUP BY date
        ORDER BY date DESC
        LIMIT 14
    """
    print(pd.read_sql_query(q_recent, conn).to_string(index=False))

    print("\n=== RECENT ITEMS (DEC 10-12) ===")
    q_items = """
        SELECT date, substr(logged_at, 12, 5) AS time, meal_name, ROUND(calories,0) AS kcal,
               ROUND(protein_g,1) AS prot, ROUND(carbs_g,1) AS carb, ROUND(fat_g,1) AS fat,
               ROUND(sodium_mg,0) AS sod_mg
        FROM nutrition_logs
        WHERE source='google_health' AND date >= '2026-12-10'
        ORDER BY logged_at DESC
    """
    print(pd.read_sql_query(q_items, conn).to_string(index=False))
    conn.close()


if __name__ == "__main__":
    main()
