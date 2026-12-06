import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW = ROOT / "data" / "raw" / "fred_vintages"
PRICES = ROOT / "data" / "raw" / "prices"
PREVIOUS = ROOT / "data" / "processed" / "fred_point_in_time"
OUTPUT = ROOT / "data" / "processed" / "fred_final"
AUDIT = ROOT / "results" / "audit"

OUTPUT.mkdir(parents=True, exist_ok=True)
AUDIT.mkdir(parents=True, exist_ok=True)

START_DATE = pd.Timestamp("2010-06-29")
END_DATE = pd.Timestamp("2026-10-30")

INDICATORS = [
    "DGS10",
    "DGS2",
    "DFII10",
    "ICSA",
    "VIXCLS",
    "DCOILWTICO"
]

DERIVED = {
    "T10Y2Y": ("DGS10", "DGS2"),
    "T10YIE": ("DGS10", "DFII10")
}

FINAL_INDICATORS = INDICATORS + list(DERIVED)

prices = pd.read_csv(PRICES / "TSLA.csv")

prices.columns = [
    str(c).strip().lower()
    for c in prices.columns
]

prices["date"] = pd.to_datetime(
    prices["date"],
    errors="raise"
)

calendar = (
    prices.loc[
        prices["date"].between(START_DATE, END_DATE),
        "date"
    ]
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)

coverage = pd.read_csv(
    AUDIT / "fred_vintage_coverage.csv"
)

first_vintages = coverage.set_index(
    "indicator"
)["first_vintage"].to_dict()

datasets = {}

for indicator in INDICATORS:

    df = pd.read_csv(
        RAW / f"{indicator}_vintages.csv"
    )

    for column in [
        "observation_date",
        "realtime_start",
        "realtime_end"
    ]:

        df[column] = pd.to_datetime(
            df[column],
            errors="raise"
        )

    df["numeric_value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    df = df.sort_values(
        ["observation_date", "realtime_start"]
    ).reset_index(drop=True)

    datasets[indicator] = {
        "observation": df["observation_date"].to_numpy(
            dtype="datetime64[ns]"
        ),
        "start": df["realtime_start"].to_numpy(
            dtype="datetime64[ns]"
        ),
        "end": df["realtime_end"].to_numpy(
            dtype="datetime64[ns]"
        ),
        "value": df["numeric_value"].to_numpy(
            dtype=float
        ),
        "first_vintage": pd.Timestamp(
            first_vintages[indicator]
        )
    }

    print(f"Loaded {indicator}: {len(df):,} records")


def get_snapshot(indicator, as_of):

    data = datasets[indicator]

    if as_of < data["first_vintage"]:
        return {}

    cutoff = as_of.to_datetime64()

    eligible = (
        (data["observation"] <= cutoff) &
        (data["start"] <= cutoff) &
        (data["end"] >= cutoff) &
        np.isfinite(data["value"])
    )

    indices = np.flatnonzero(eligible)

    snapshot = {}

    for index in indices:

        observation = pd.Timestamp(
            data["observation"][index]
        )

        value = float(data["value"][index])

        if observation in snapshot:

            if not np.isclose(
                snapshot[observation]["value"],
                value,
                rtol=0,
                atol=1e-10
            ):

                raise RuntimeError(
                    f"Conflicting vintage values: "
                    f"{indicator}, {as_of}, {observation}"
                )

        snapshot[observation] = {
            "value": value,
            "realtime_start": pd.Timestamp(
                data["start"][index]
            ),
            "realtime_end": pd.Timestamp(
                data["end"][index]
            )
        }

    return snapshot


records = []
audit_records = []

for index, date in enumerate(calendar):

    as_of = date - pd.Timedelta(days=1)

    row = {
        "date": date
    }

    snapshots = {
        indicator: get_snapshot(indicator, as_of)
        for indicator in INDICATORS
    }

    for indicator in INDICATORS:

        snapshot = snapshots[indicator]

        row[indicator] = np.nan

        if not snapshot:
            continue

        observation = max(snapshot)

        selected = snapshot[observation]

        row[indicator] = selected["value"]

        audit_records.append({
            "date": date,
            "as_of_date": as_of,
            "indicator": indicator,
            "observation_date": observation,
            "value": selected["value"],
            "observation_age_days": (
                as_of - observation
            ).days,
            "realtime_start": selected["realtime_start"],
            "realtime_end": selected["realtime_end"],
            "source": indicator
        })

    for indicator, components in DERIVED.items():

        first, second = components

        row[indicator] = np.nan

        common_dates = (
            snapshots[first].keys() &
            snapshots[second].keys()
        )

        if not common_dates:
            continue

        observation = max(common_dates)

        first_record = snapshots[first][observation]
        second_record = snapshots[second][observation]

        value = round(
            first_record["value"] -
            second_record["value"],
            10
        )

        row[indicator] = value

        audit_records.append({
            "date": date,
            "as_of_date": as_of,
            "indicator": indicator,
            "observation_date": observation,
            "value": value,
            "observation_age_days": (
                as_of - observation
            ).days,
            "realtime_start": max(
                first_record["realtime_start"],
                second_record["realtime_start"]
            ),
            "realtime_end": min(
                first_record["realtime_end"],
                second_record["realtime_end"]
            ),
            "source": f"{first}-{second}"
        })

    records.append(row)

    if (index + 1) % 500 == 0:

        print(
            f"Processed {index + 1:,}/"
            f"{len(calendar):,} trading dates"
        )

final = pd.DataFrame(records)

audit = pd.DataFrame(audit_records)

checks = {
    "duplicate_trading_dates": int(
        final["date"].duplicated().sum()
    ),
    "duplicate_audit_records": int(
        audit.duplicated(
            ["date", "indicator"]
        ).sum()
    ),
    "future_observations": int(
        (
            audit["observation_date"] >
            audit["as_of_date"]
        ).sum()
    ),
    "future_vintages": int(
        (
            audit["realtime_start"] >
            audit["as_of_date"]
        ).sum()
    ),
    "expired_vintages": int(
        (
            audit["realtime_end"] <
            audit["as_of_date"]
        ).sum()
    ),
    "incorrect_cutoffs": int(
        (
            audit["as_of_date"] !=
            audit["date"] - pd.Timedelta(days=1)
        ).sum()
    ),
    "invalid_values": int(
        (~np.isfinite(audit["value"])).sum()
    )
}

print("\nFINAL TEMPORAL VALIDATION")

for name, count in checks.items():

    print(f"{name}: {count}")

if any(checks.values()):

    raise SystemExit(
        "Final temporal validation failed."
    )

summary = []

for indicator in FINAL_INDICATORS:

    available = final.loc[
        final[indicator].notna(),
        "date"
    ]

    ages = audit.loc[
        audit["indicator"] == indicator,
        "observation_age_days"
    ]

    summary.append({
        "indicator": indicator,
        "available_dates": len(available),
        "missing_dates": int(
            final[indicator].isna().sum()
        ),
        "coverage_pct": round(
            100 * len(available) / len(final),
            4
        ),
        "first_available_date": available.min(),
        "last_available_date": available.max(),
        "mean_observation_age": round(
            ages.mean(), 2
        ),
        "max_observation_age": ages.max(),
        "source": (
            "-".join(DERIVED[indicator])
            if indicator in DERIVED
            else "ALFRED"
        )
    })

summary_df = pd.DataFrame(summary)

previous = pd.read_csv(
    PREVIOUS / "fred_point_in_time_combined.csv"
)

previous["date"] = pd.to_datetime(
    previous["date"],
    errors="raise"
)

comparison = []

for indicator in FINAL_INDICATORS:

    merged = final[
        ["date", indicator]
    ].merge(
        previous[["date", indicator]],
        on="date",
        suffixes=("_final", "_previous"),
        validate="one_to_one"
    )

    new = merged[f"{indicator}_final"]
    old = merged[f"{indicator}_previous"]

    comparable = new.notna() & old.notna()

    differences = (
        new[comparable] -
        old[comparable]
    ).abs()

    changed = ~np.isclose(
        new[comparable],
        old[comparable],
        rtol=0,
        atol=1e-10
    )

    comparison.append({
        "indicator": indicator,
        "comparable_dates": int(comparable.sum()),
        "changed_values": int(changed.sum()),
        "newly_available_dates": int(
            (new.notna() & old.isna()).sum()
        ),
        "newly_missing_dates": int(
            (new.isna() & old.notna()).sum()
        ),
        "mean_absolute_difference": (
            differences.mean()
        ),
        "max_absolute_difference": (
            differences.max()
        )
    })

comparison_df = pd.DataFrame(comparison)

final.to_csv(
    OUTPUT / "fred_final.csv",
    index=False
)

audit.to_csv(
    AUDIT / "fred_final_provenance.csv",
    index=False
)

summary_df.to_csv(
    AUDIT / "fred_final_summary.csv",
    index=False
)

comparison_df.to_csv(
    AUDIT / "fred_final_comparison.csv",
    index=False
)

pd.DataFrame(
    list(checks.items()),
    columns=["check", "errors"]
).to_csv(
    AUDIT / "fred_final_validation.csv",
    index=False
)

complete = final.dropna(
    subset=FINAL_INDICATORS
)

print("\n" + "=" * 100)
print("FINAL FRED COVERAGE SUMMARY")
print("=" * 100)

print(summary_df.to_string(index=False))

print("\n" + "=" * 100)
print("COMPARISON WITH PREVIOUS RECONSTRUCTION")
print("=" * 100)

print(comparison_df.to_string(index=False))

print("\nEXCLUDED FROM PRIMARY DATASET")

print("BAA10Y: limited coverage and prolonged staleness")
print("DTWEXBGS: archival coverage begins in 2019")

print(f"\nTotal trading dates: {len(final):,}")
print(f"Complete trading dates: {len(complete):,}")
print(f"First complete date: {complete['date'].min()}")
print(f"Last complete date: {complete['date'].max()}")

print("\nAll temporal validation checks passed.")

print(
    f"\nFinal dataset: "
    f"{OUTPUT / 'fred_final.csv'}"
)