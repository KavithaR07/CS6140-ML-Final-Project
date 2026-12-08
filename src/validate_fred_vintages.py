import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "raw" / "fred_vintages"
OUTPUT = ROOT / "results" / "audit"

OUTPUT.mkdir(parents=True, exist_ok=True)

CUTOFF = pd.Timestamp("2026-10-30")

coverage = pd.read_csv(
    OUTPUT / "fred_vintage_coverage.csv"
)

first_vintages = coverage.set_index(
    "indicator"
)["first_vintage"].to_dict()

indicators = list(first_vintages.keys())

results = []

date_columns = [
    "observation_date",
    "realtime_start",
    "realtime_end",
    "request_start",
    "request_end"
]

for indicator in indicators:

    print(f"\nValidating {indicator}...")

    file = INPUT / f"{indicator}_vintages.csv"

    if not file.exists():
        raise SystemExit(f"Missing file: {file.name}")

    df = pd.read_csv(file)

    total_records = len(df)
    duplicate_records = int(df.duplicated().sum())

    for column in date_columns:
        df[column] = pd.to_datetime(
            df[column],
            errors="coerce"
        )

    first_vintage = pd.Timestamp(
        first_vintages[indicator]
    )

    invalid_dates = int(
        df[date_columns].isna().any(axis=1).sum()
    )

    invalid_intervals = int(
        (df["realtime_start"] > df["realtime_end"]).sum()
    )

    before_archive = int(
        (df["realtime_start"] < first_vintage).sum()
    )

    before_observation = int(
        (df["realtime_start"] < df["observation_date"]).sum()
    )

    after_cutoff = int(
        (
            (df["observation_date"] > CUTOFF) |
            (df["realtime_start"] > CUTOFF) |
            (df["realtime_end"] > CUTOFF)
        ).sum()
    )

    outside_request = int(
        (
            (df["realtime_start"] < df["request_start"]) |
            (df["realtime_end"] > df["request_end"])
        ).sum()
    )

    boundary_start_records = int(
        (df["realtime_start"] == df["request_start"]).sum()
    )

    boundary_end_records = int(
        (df["realtime_end"] == df["request_end"]).sum()
    )

    df["numeric_value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    missing_values = int(
        df["numeric_value"].isna().sum()
    )

    revision_counts = (
        df.dropna(subset=["numeric_value"])
        .groupby("observation_date")["numeric_value"]
        .nunique()
    )

    revised_observations = int(
        (revision_counts > 1).sum()
    )

    overlapping_intervals = 0
    conflicting_intervals = 0

    valid = df.dropna(subset=date_columns)

    for _, group in valid.groupby("observation_date"):

        group = group.sort_values(
            ["realtime_start", "realtime_end"]
        )

        active = []

        for row in group.itertuples(index=False):

            active = [
                item for item in active
                if item[0] >= row.realtime_start
            ]

            current_value = row.numeric_value

            for previous_end, previous_value in active:

                overlapping_intervals += 1

                both_missing = (
                    pd.isna(current_value) and
                    pd.isna(previous_value)
                )

                same_numeric = (
                    pd.notna(current_value) and
                    pd.notna(previous_value) and
                    current_value == previous_value
                )

                if not (both_missing or same_numeric):
                    conflicting_intervals += 1

            active.append(
                (row.realtime_end, current_value)
            )

    critical_errors = (
        invalid_dates +
        invalid_intervals +
        before_archive +
        before_observation +
        after_cutoff +
        outside_request +
        conflicting_intervals +
        duplicate_records
    )

    status = (
        "PASS"
        if critical_errors == 0
        else "REVIEW REQUIRED"
    )

    result = {
        "indicator": indicator,
        "total_records": total_records,
        "invalid_dates": invalid_dates,
        "invalid_intervals": invalid_intervals,
        "before_archive": before_archive,
        "before_observation": before_observation,
        "after_cutoff": after_cutoff,
        "outside_request": outside_request,
        "duplicate_records": duplicate_records,
        "overlapping_intervals": overlapping_intervals,
        "conflicting_intervals": conflicting_intervals,
        "boundary_start_records": boundary_start_records,
        "boundary_end_records": boundary_end_records,
        "missing_values": missing_values,
        "revised_observations": revised_observations,
        "status": status
    }

    results.append(result)

    for key, value in result.items():
        print(f"{key}: {value}")

summary = pd.DataFrame(results)

output_file = OUTPUT / "fred_vintage_validation.csv"

summary.to_csv(output_file, index=False)

print("\n" + "=" * 100)
print("FRED VINTAGE VALIDATION SUMMARY")
print("=" * 100)

print(summary.to_string(index=False))

print("\nTOTALS")

numeric_columns = summary.select_dtypes(
    include="number"
).columns

for column in numeric_columns:
    print(f"{column}: {summary[column].sum():,}")

passed = int((summary["status"] == "PASS").sum())

print(f"\nIndicators passed: {passed}/{len(summary)}")

print(f"\nSaved to: {output_file}")