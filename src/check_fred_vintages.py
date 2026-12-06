import os
import time
import requests
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results" / "audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

API_KEY = os.getenv("FRED_API_KEY")

if not API_KEY:
    raise SystemExit("FRED API key is not configured.")

URL = "https://api.stlouisfed.org/fred/series/vintagedates"

INDICATORS = [
    "BAA10Y",
    "DCOILWTICO",
    "DFII10",
    "DGS10",
    "DGS2",
    "DTWEXBGS",
    "ICSA",
    "T10Y2Y",
    "T10YIE",
    "VIXCLS"
]

START_DATE = pd.Timestamp("2010-06-29")
END_DATE = pd.Timestamp("2026-10-30")

results = []

for indicator in INDICATORS:
    print(f"\nChecking {indicator}...")

    params = {
        "series_id": indicator,
        "api_key": API_KEY,
        "file_type": "json",
        "realtime_start": "1776-07-04",
        "realtime_end": "9999-12-31",
        "sort_order": "asc",
        "limit": 10000
    }

    try:
        response = requests.get(URL, params=params, timeout=60)

        if response.status_code != 200:
            print(f"HTTP error: {response.status_code}")
            results.append({
                "indicator": indicator,
                "status": "API error"
            })
            continue

        data = response.json()
        dates = pd.to_datetime(data.get("vintage_dates", []))

        if len(dates) == 0:
            print("No vintage dates found.")

            results.append({
                "indicator": indicator,
                "status": "No vintages"
            })
            continue

        within_period = dates[
            (dates >= START_DATE) &
            (dates <= END_DATE)
        ]

        status = (
            "Starts before research period"
            if dates.min() <= START_DATE
            else "Starts after research period"
        )

        results.append({
            "indicator": indicator,
            "first_vintage": dates.min().date(),
            "last_vintage": dates.max().date(),
            "total_vintages": data.get("count", len(dates)),
            "retrieved_vintages": len(dates),
            "vintages_in_research_period": len(within_period),
            "status": status
        })

        print(f"First vintage: {dates.min().date()}")
        print(f"Last vintage: {dates.max().date()}")
        print(f"Total vintages: {data.get('count', len(dates))}")
        print(f"Vintages in research period: {len(within_period)}")
        print(f"Status: {status}")

    except requests.RequestException:
        print("Network request failed.")

        results.append({
            "indicator": indicator,
            "status": "Request failed"
        })

    finally:
        time.sleep(0.6)

summary = pd.DataFrame(results)

output_file = OUTPUT / "fred_vintage_coverage.csv"
summary.to_csv(output_file, index=False)

print("\n" + "=" * 80)
print("FRED HISTORICAL VINTAGE COVERAGE")
print("=" * 80)
print(summary.to_string(index=False))
print(f"\nSaved to: {output_file}")