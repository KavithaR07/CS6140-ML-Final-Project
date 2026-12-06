import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "raw" / "fred_vintages"
OUTPUT = ROOT / "data" / "processed" / "fred_vintages_cleaned"
AUDIT = ROOT / "results" / "audit"

OUTPUT.mkdir(parents=True, exist_ok=True)
AUDIT.mkdir(parents=True, exist_ok=True)

CUTOFF = pd.Timestamp("2026-10-30")

coverage = pd.read_csv(
    AUDIT / "fred_vintage_coverage.csv"
)

first_vintages = coverage.set_index(
    "indicator"
)["first_vintage"].to_dict()

date_columns = [
    "observation_date",
    "realtime_start",
    "realtime_end",
    "request_start",
    "request_end"
]

results = []
excluded_records = []

for indicator, first_vintage in first_vintages.items():

    print(f"\nCleaning {indicator}...")

    file = INPUT / f"{indicator}_vintages.csv"

    if not file.exists():
        raise SystemExit(f"Missing file: {file.name}")

    df = pd.read_csv(file)

    original_count = len(df)

    for column in date_columns:
        df[column] = pd.to_datetime(
            df[column],
            errors="coerce"
        )

    first_vintage = pd.Timestamp(first_vintage)

    df["numeric_value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    flagged = df[
        df["realtime_start"] < df["observation_date"]
    ].copy()

    flagged_dates = flagged["observation_date"].unique()

    exclusion_mask = df["observation_date"].isin(
        flagged_dates
    )

    excluded = df[exclusion_mask].copy()

    excluded["exclusion_reason"] = (
        "Observation date has premature vintage availability"
    )

    if not excluded.empty:
        excluded_records.append(excluded)

    cleaned = df[~exclusion_mask].copy()

    cleaned = cleaned.drop_duplicates()

    cleaned = cleaned.sort_values(
        [
            "observation_date",
            "realtime_start",
            "realtime_end"
        ]
    ).reset_index(drop=True)

    invalid_dates = int(
        cleaned[date_columns].isna().any(axis=1).sum()
    )

    invalid_intervals = int(
        (
            cleaned["realtime_start"] >
            cleaned["realtime_end"]
        ).sum()
    )

    before_observation = int(
        (
            cleaned["realtime_start"] <
            cleaned["observation_date"]
        ).sum()
    )

    before_archive = int(
        (
            cleaned["realtime_start"] <
            first_vintage
        ).sum()
    )

    after_cutoff = int(
        (
            (cleaned["observation_date"] > CUTOFF) |
            (cleaned["realtime_start"] > CUTOFF) |
            (cleaned["realtime_end"] > CUTOFF)
        ).sum()
    )

    outside_request = int(
        (
            (
                cleaned["realtime_start"] <
                cleaned["request_start"]
            ) |
            (
                cleaned["realtime_end"] >
                cleaned["request_end"]
            )
        ).sum()
    )

    duplicate_records = int(
        cleaned.duplicated().sum()
    )

    missing_values = int(
        cleaned["numeric_value"].isna().sum()
    )

    revised_observations = int(
        (
            cleaned.dropna(subset=["numeric_value"])
            .groupby("observation_date")["numeric_value"]
            .nunique() > 1
        ).sum()
    )

    critical_errors = (
        invalid_dates +
        invalid_intervals +
        before_observation +
        before_archive +
        after_cutoff +
        outside_request +
        duplicate_records
    )

    status = (
        "PASS"
        if critical_errors == 0
        else "REVIEW REQUIRED"
    )

    output_file = (
        OUTPUT / f"{indicator}_vintages_cleaned.csv"
    )

    cleaned.to_csv(output_file, index=False)

    result = {
        "indicator": indicator,
        "original_records": original_count,
        "flagged_records": len(flagged),
        "excluded_observation_dates": len(flagged_dates),
        "removed_records": original_count - len(cleaned),
        "cleaned_records": len(cleaned),
        "invalid_dates": invalid_dates,
        "invalid_intervals": invalid_intervals,
        "before_observation": before_observation,
        "before_archive": before_archive,
        "after_cutoff": after_cutoff,
        "outside_request": outside_request,
        "duplicate_records": duplicate_records,
        "missing_values_retained": missing_values,
        "revised_observations": revised_observations,
        "status": status
    }

    results.append(result)

    for key, value in result.items():
        print(f"{key}: {value}")

    print(f"Saved: {output_file.name}")

summary = pd.DataFrame(results)

summary_file = AUDIT / "fred_vintage_cleaning_summary.csv"

summary.to_csv(summary_file, index=False)

excluded_file = AUDIT / "fred_vintage_excluded_records.csv"

if excluded_records:
    excluded_df = pd.concat(
        excluded_records,
        ignore_index=True
    )
else:
    excluded_df = pd.DataFrame(
        columns=[
            "series_id",
            "observation_date",
            "realtime_start",
            "realtime_end",
            "value",
            "request_start",
            "request_end",
            "numeric_value",
            "exclusion_reason"
        ]
    )

excluded_df.to_csv(excluded_file, index=False)

print("\n" + "=" * 100)
print("FRED VINTAGE CLEANING SUMMARY")
print("=" * 100)

print(summary.to_string(index=False))

print("\nTOTALS")

for column in summary.select_dtypes(
    include="number"
).columns:
    print(f"{column}: {summary[column].sum():,}")

passed = int((summary["status"] == "PASS").sum())

print(f"\nIndicators passed: {passed}/{len(summary)}")
print(f"Excluded records saved: {len(excluded_df):,}")
print(f"\nCleaned datasets: {OUTPUT}")
print(f"Cleaning summary: {summary_file}")
print(f"Excluded records: {excluded_file}")

if passed != len(summary):
    raise SystemExit("Some indicators require further review.")