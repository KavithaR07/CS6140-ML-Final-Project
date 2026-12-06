import os
import time
import requests
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PREVIOUS = (
    ROOT / "data" / "processed" / "fred_point_in_time"
)

FINAL = (
    ROOT / "data" / "processed" / "fred_final"
)

AUDIT = ROOT / "results" / "audit"

API_KEY = os.getenv("FRED_API_KEY")

if not API_KEY:
    raise SystemExit("FRED API key is not configured.")

URL = "https://api.stlouisfed.org/fred/series/observations"

INDICATORS = [
    "VIXCLS",
    "DCOILWTICO"
]

session = requests.Session()

results = []

previous = pd.read_csv(
    PREVIOUS / "fred_point_in_time_combined.csv",
    parse_dates=["date"]
)

final = pd.read_csv(
    FINAL / "fred_final.csv",
    parse_dates=["date"]
)

provenance = pd.read_csv(
    AUDIT / "fred_final_provenance.csv",
    parse_dates=[
        "date",
        "as_of_date",
        "observation_date",
        "realtime_start",
        "realtime_end"
    ]
)

if set(previous["date"]) != set(final["date"]):
    raise RuntimeError("Trading calendars do not match.")


def fetch_snapshot(indicator, as_of_date):

    params = {
        "series_id": indicator,
        "api_key": API_KEY,
        "file_type": "json",
        "realtime_start": as_of_date,
        "realtime_end": as_of_date,
        "observation_start": "2005-01-01",
        "observation_end": as_of_date,
        "output_type": 1,
        "sort_order": "desc",
        "limit": 100000
    }

    for attempt in range(3):

        try:

            response = session.get(
                URL,
                params=params,
                timeout=120
            )

            if response.status_code == 200:

                data = response.json()

                observations = data.get(
                    "observations", []
                )

                count = int(
                    data.get("count", 0)
                )

                if len(observations) != count:
                    raise RuntimeError(
                        "Incomplete snapshot response."
                    )

                return observations

            print(
                f"HTTP status: {response.status_code}"
            )

            if response.status_code not in [
                429, 500, 502, 503, 504
            ]:
                break

        except requests.RequestException:

            print(
                f"Request attempt {attempt + 1} failed."
            )

        time.sleep(5 * (attempt + 1))

    raise RuntimeError(
        f"Snapshot request failed for "
        f"{indicator} on {as_of_date}"
    )


for indicator in INDICATORS:

    comparison = final[
        ["date", indicator]
    ].merge(
        previous[["date", indicator]],
        on="date",
        suffixes=("_final", "_previous"),
        validate="one_to_one"
    )

    new = comparison[f"{indicator}_final"]

    old = comparison[f"{indicator}_previous"]

    changed = comparison.loc[
        ~np.isclose(
            new,
            old,
            rtol=0,
            atol=1e-10,
            equal_nan=True
        )
    ].copy()

    print("\n" + "=" * 70)
    print(f"VERIFYING {indicator}")
    print(f"Changed values: {len(changed)}")
    print("=" * 70)

    source = provenance.loc[
        provenance["indicator"] == indicator
    ].copy()

    changed = changed.merge(
        source[
            [
                "date",
                "as_of_date",
                "observation_date",
                "value"
            ]
        ],
        on="date",
        how="left",
        validate="one_to_one"
    )

    for _, row in changed.iterrows():

        prediction_date = row["date"]

        as_of_date = (
            prediction_date - pd.Timedelta(days=1)
        )

        local_value = row[f"{indicator}_final"]

        result = {
            "indicator": indicator,
            "prediction_date": prediction_date,
            "as_of_date": as_of_date,
            "previous_value": row[
                f"{indicator}_previous"
            ],
            "local_observation_date": row[
                "observation_date"
            ],
            "local_value": local_value,
            "api_observation_date": pd.NaT,
            "api_value": np.nan,
            "absolute_difference": np.nan,
            "observation_date_match": False,
            "value_match": False,
            "status": ""
        }

        if (
            row["as_of_date"] != as_of_date or
            not np.isclose(
                row["value"],
                local_value,
                rtol=0,
                atol=1e-10
            )
        ):

            result["status"] = "PROVENANCE_ERROR"

            results.append(result)

            print(
                f"{prediction_date.date()} | "
                "PROVENANCE_ERROR"
            )

            continue

        try:

            observations = fetch_snapshot(
                indicator,
                as_of_date.strftime("%Y-%m-%d")
            )

        except RuntimeError as error:

            result["status"] = "API_ERROR"

            results.append(result)

            print(error)

            continue

        snapshot = pd.DataFrame(observations)

        if snapshot.empty:

            result["status"] = "FAIL_API_EMPTY"

            results.append(result)

            time.sleep(1)

            continue

        snapshot["observation_date"] = pd.to_datetime(
            snapshot["date"],
            errors="raise"
        )

        snapshot["numeric_value"] = pd.to_numeric(
            snapshot["value"],
            errors="coerce"
        )

        snapshot = snapshot.loc[
            (
                snapshot["observation_date"] <=
                as_of_date
            ) &
            np.isfinite(snapshot["numeric_value"])
        ].copy()

        if snapshot.empty:

            result["status"] = "FAIL_NO_ELIGIBLE_VALUE"

            results.append(result)

            time.sleep(1)

            continue

        latest_date = snapshot[
            "observation_date"
        ].max()

        latest = snapshot.loc[
            snapshot["observation_date"] == latest_date
        ]

        if latest["numeric_value"].nunique() != 1:

            result["status"] = "API_CONFLICT"

            results.append(result)

            time.sleep(1)

            continue

        api_date = latest_date

        api_value = float(
            latest.iloc[0]["numeric_value"]
        )

        date_match = bool(
            row["observation_date"] == api_date
        )

        value_match = bool(
            np.isclose(
                local_value,
                api_value,
                rtol=0,
                atol=1e-10
            )
        )

        result["api_observation_date"] = api_date

        result["api_value"] = api_value

        result["absolute_difference"] = abs(
            local_value - api_value
        )

        result["observation_date_match"] = date_match

        result["value_match"] = value_match

        result["status"] = (
            "PASS"
            if date_match and value_match
            else "MISMATCH"
        )

        results.append(result)

        print(
            f"{prediction_date.date()} | "
            f"Local: {local_value} | "
            f"API: {api_value} | "
            f"{result['status']}"
        )

        time.sleep(1)


verification = pd.DataFrame(results)

if verification.empty:

    raise SystemExit(
        "No changed values found. Check input datasets."
    )

output_file = (
    AUDIT / "fred_targeted_snapshot_verification.csv"
)

verification.to_csv(
    output_file,
    index=False
)

summary = pd.crosstab(
    verification["indicator"],
    verification["status"]
)

summary_file = (
    AUDIT / "fred_targeted_verification_summary.csv"
)

summary.to_csv(summary_file)

passed = int(
    (verification["status"] == "PASS").sum()
)

failed = len(verification) - passed

print("\n" + "=" * 100)
print("TARGETED FRED VERIFICATION SUMMARY")
print("=" * 100)

print(summary.to_string())

print(f"\nTotal checks: {len(verification)}")
print(f"Passed checks: {passed}")
print(f"Checks requiring review: {failed}")

print(f"\nDetailed results: {output_file}")
print(f"Summary: {summary_file}")

expected = {
    "VIXCLS": 32,
    "DCOILWTICO": 8
}

actual = verification[
    "indicator"
].value_counts().to_dict()

if actual != expected:

    raise SystemExit(
        f"Unexpected verification counts: {actual}"
    )

if failed > 0:

    print("\nRECORDS REQUIRING REVIEW")

    print(
        verification.loc[
            verification["status"] != "PASS"
        ].to_string(index=False)
    )

    raise SystemExit(
        "Some targeted snapshots require review."
    )

print("\nAll 40 changed FRED values verified successfully.")