import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "processed" / "fred_point_in_time"
AUDIT = ROOT / "results" / "audit"

AUDIT.mkdir(parents=True, exist_ok=True)

LIMITS = {
    "BAA10Y": 7,
    "ICSA": 14,
    "DCOILWTICO": 10
}

results = []
stale_records = []

for indicator, limit in LIMITS.items():

    df = pd.read_csv(
        INPUT / f"{indicator}_point_in_time.csv"
    )

    available = df[df["status"] == "AVAILABLE"].copy()

    stale = available[
        available["observation_age_days"] > limit
    ].copy()

    stale["review_threshold_days"] = limit

    stale_records.append(stale)

    ages = available["observation_age_days"]

    result = {
        "indicator": indicator,
        "available_dates": len(available),
        "review_threshold_days": limit,
        "stale_dates": len(stale),
        "stale_percentage": round(
            100 * len(stale) / len(available), 4
        ),
        "mean_age": round(ages.mean(), 2),
        "median_age": ages.median(),
        "p90_age": ages.quantile(0.90),
        "p95_age": ages.quantile(0.95),
        "p99_age": ages.quantile(0.99),
        "max_age": ages.max()
    }

    results.append(result)

    print("\n" + "=" * 70)
    print(indicator)
    print("=" * 70)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nTen oldest observations:")

    columns = [
        "date",
        "as_of_date",
        "observation_date",
        "realtime_start",
        "value",
        "observation_age_days"
    ]

    print(
        stale.nlargest(
            10, "observation_age_days"
        )[columns].to_string(index=False)
    )

summary = pd.DataFrame(results)

summary.to_csv(
    AUDIT / "fred_freshness_summary.csv",
    index=False
)

pd.concat(
    stale_records,
    ignore_index=True
).to_csv(
    AUDIT / "fred_stale_observations.csv",
    index=False
)

print("\n" + "=" * 100)
print("FRED FRESHNESS AUDIT SUMMARY")
print("=" * 100)

print(summary.to_string(index=False))

print("\nAudit files saved successfully.")