import os
import time
import requests
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "raw" / "fred_vintages"
OUTPUT.mkdir(parents=True, exist_ok=True)

API_KEY = os.getenv("FRED_API_KEY")

if not API_KEY:
    raise SystemExit("FRED API key is not configured.")

URL = "https://api.stlouisfed.org/fred/series/observations"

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

PERIODS = [
    ("2005-01-01", "2009-12-31"),
    ("2010-01-01", "2014-12-31"),
    ("2015-01-01", "2019-12-31"),
    ("2020-01-01", "2024-12-31"),
    ("2025-01-01", "2026-10-30")
]

OBSERVATION_START = "2005-01-01"
CUTOFF_DATE = "2026-10-30"
LIMIT = 100000

coverage_file = (
    ROOT / "results" / "audit" / "fred_vintage_coverage.csv"
)

if not coverage_file.exists():
    raise SystemExit("FRED vintage coverage audit is missing.")

coverage = pd.read_csv(coverage_file)

first_vintages = coverage.set_index(
    "indicator"
)["first_vintage"].to_dict()

session = requests.Session()
summary = []

for indicator in INDICATORS:
    print(f"\nDownloading {indicator}...")

    first_vintage = first_vintages.get(indicator)

    if pd.isna(first_vintage):
        raise SystemExit(
            f"No verified vintage coverage for {indicator}."
        )

    first_vintage = str(first_vintage)

    print(f"Earliest archived vintage: {first_vintage}")

    records = []

    for period_start, period_end in PERIODS:

        if period_end < first_vintage:
            print(
                f"Skipping {period_start} to {period_end}: "
                "No archived coverage"
            )
            continue

        period_start = max(period_start, first_vintage)

        print(f"Period: {period_start} to {period_end}")

        offset = 0
        period_records = []
        expected_count = None

        while True:
            params = {
                "series_id": indicator,
                "api_key": API_KEY,
                "file_type": "json",
                "observation_start": OBSERVATION_START,
                "observation_end": CUTOFF_DATE,
                "realtime_start": period_start,
                "realtime_end": period_end,
                "output_type": 1,
                "limit": LIMIT,
                "offset": offset,
                "sort_order": "asc"
            }

            response = None

            for attempt in range(3):
                try:
                    response = session.get(
                        URL,
                        params=params,
                        timeout=120
                    )

                    if response.status_code == 200:
                        break

                    print(
                        f"HTTP status: {response.status_code}"
                    )

                    print(
                        response.text.replace(
                            API_KEY,
                            "[REDACTED]"
                        )
                    )

                    if response.status_code not in [
                        429, 500, 502, 503, 504
                    ]:
                        break

                except requests.RequestException:
                    print(f"Attempt {attempt + 1} failed.")

                time.sleep(5 * (attempt + 1))

            if response is None or response.status_code != 200:
                raise SystemExit(
                    f"Download failed for {indicator}: "
                    f"{period_start} to {period_end}"
                )

            data = response.json()

            batch = data.get("observations", [])
            count = int(data.get("count", 0))

            if expected_count is None:
                expected_count = count

            elif count != expected_count:
                raise SystemExit(
                    f"Record count changed for {indicator}."
                )

            for record in batch:
                record["request_start"] = period_start
                record["request_end"] = period_end

            period_records.extend(batch)

            print(
                f"Retrieved {len(period_records):,} "
                f"of {count:,} records"
            )

            if len(period_records) >= count:
                break

            if not batch:
                raise SystemExit(
                    f"Incomplete download for {indicator}."
                )

            offset += len(batch)
            time.sleep(1)

        if len(period_records) != expected_count:
            raise SystemExit(
                f"Record count mismatch for {indicator}."
            )

        records.extend(period_records)
        time.sleep(1)

    if not records:
        raise SystemExit(
            f"No observations returned for {indicator}."
        )

    df = pd.DataFrame(records)

    df = df.rename(columns={
        "date": "observation_date"
    })

    df["series_id"] = indicator

    df = df[
        [
            "series_id",
            "observation_date",
            "realtime_start",
            "realtime_end",
            "value",
            "request_start",
            "request_end"
        ]
    ]

    original_count = len(df)

    df = df.drop_duplicates()

    duplicates_removed = original_count - len(df)

    df = df.sort_values(
        [
            "observation_date",
            "realtime_start",
            "realtime_end"
        ]
    ).reset_index(drop=True)

    missing_values = pd.to_numeric(
        df["value"],
        errors="coerce"
    ).isna().sum()

    output_file = OUTPUT / f"{indicator}_vintages.csv"

    df.to_csv(output_file, index=False)

    summary.append({
        "indicator": indicator,
        "earliest_archived_vintage": first_vintage,
        "records": len(df),
        "unique_observation_dates":
            df["observation_date"].nunique(),
        "unique_realtime_start_dates":
            df["realtime_start"].nunique(),
        "first_observation":
            df["observation_date"].min(),
        "last_observation":
            df["observation_date"].max(),
        "first_realtime_start":
            df["realtime_start"].min(),
        "last_realtime_start":
            df["realtime_start"].max(),
        "missing_values": missing_values,
        "duplicates_removed": duplicates_removed
    })

    print(f"Saved: {output_file.name}")
    print(f"Total records: {len(df):,}")
    print(f"Missing values: {missing_values:,}")
    print(f"Duplicates removed: {duplicates_removed:,}")

summary_df = pd.DataFrame(summary)

audit_folder = ROOT / "results" / "audit"
audit_folder.mkdir(parents=True, exist_ok=True)

summary_df.to_csv(
    audit_folder / "fred_vintage_download_summary.csv",
    index=False
)

print("\n" + "=" * 100)
print("HISTORICAL FRED DOWNLOAD SUMMARY")
print("=" * 100)

print(summary_df.to_string(index=False))

print(f"\nTotal indicators downloaded: {len(summary_df)}")
print(f"Total records: {summary_df['records'].sum():,}")
print(f"\nSaved datasets to: {OUTPUT}")