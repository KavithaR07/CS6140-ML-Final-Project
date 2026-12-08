import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SEC = ROOT / "data" / "raw" / "sec" / "companyfacts"
PRICES = ROOT / "data" / "raw" / "prices"
CLEANED = ROOT / "data" / "processed" / "sec_core_cleaned"
OUTPUT = ROOT / "data" / "processed" / "fundamentals"
AUDIT = ROOT / "results" / "audit"

for folder in [CLEANED, OUTPUT, AUDIT]:
    folder.mkdir(parents=True, exist_ok=True)

STOCKS = ["BRK-B", "PEP", "TSLA"]

# Each stock's own trading calendar from 2008 (same start as the modeling tables), so
# Berkshire and Pepsi aren't cut to Tesla's first trading day (2010-06-29).
START_DATE = pd.Timestamp("2008-01-02")
END_DATE = pd.Timestamp("2026-10-30")

REVENUE_TAGS = [
    "Revenues",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerExcludingAssessedTax"
]

METRICS = {
    "revenue": REVENUE_TAGS,
    "net_income": ["NetIncomeLoss"],
    "assets": ["Assets"],
    "liabilities": ["Liabilities"]
}

FORMS = ["10-K", "10-Q", "10-K/A", "10-Q/A"]

FEATURES = [
    "revenue_growth_yoy",
    "profit_margin",
    "financial_leverage",
    "days_since_filing"
]

cleaning_summary = []
validation_summary = []
feature_summary = []
provenance = []
conflict_records = []


def extract_and_clean(ticker):

    with open(
        SEC / f"{ticker}.json",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    facts = data["facts"]["us-gaap"]

    records = []

    for metric, tags in METRICS.items():

        for priority, tag in enumerate(tags):

            observations = (
                facts.get(tag, {})
                .get("units", {})
                .get("USD", [])
            )

            for item in observations:

                if item.get("form") not in FORMS:
                    continue

                records.append({
                    "ticker": ticker,
                    "metric": metric,
                    "tag": tag,
                    "priority": priority,
                    "unit": "USD",
                    "start": item.get("start"),
                    "end": item.get("end"),
                    "filed": item.get("filed"),
                    "value": item.get("val"),
                    "form": item.get("form"),
                    "accession": item.get("accn")
                })

    df = pd.DataFrame(records)

    original_count = len(df)

    for column in ["start", "end", "filed"]:

        df[column] = pd.to_datetime(
            df[column],
            errors="coerce"
        )

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    invalid_required = (
        df["end"].isna() |
        df["filed"].isna() |
        df["value"].isna() |
        df["accession"].isna() |
        (~np.isfinite(df["value"]))
    )

    invalid_required_count = int(
        invalid_required.sum()
    )

    df = df.loc[~invalid_required].copy()

    invalid_filing = df["filed"] < df["end"]

    invalid_filing_count = int(
        invalid_filing.sum()
    )

    df = df.loc[~invalid_filing].copy()

    invalid_period = (
        df["start"].notna() &
        (df["start"] > df["end"])
    )

    missing_duration = (
        df["metric"].isin(
            ["revenue", "net_income"]
        ) &
        df["start"].isna()
    )

    invalid_period_count = int(
        (invalid_period | missing_duration).sum()
    )

    df = df.loc[
        ~(invalid_period | missing_duration)
    ].copy()

    after_cutoff = df["filed"] > END_DATE

    after_cutoff_count = int(
        after_cutoff.sum()
    )

    df = df.loc[~after_cutoff].copy()

    df["duration"] = (
        df["end"] - df["start"]
    ).dt.days + 1

    df["available_date"] = (
        df["filed"] + pd.Timedelta(days=1)
    )

    before_duplicates = len(df)

    df = df.drop_duplicates()

    duplicates_removed = (
        before_duplicates - len(df)
    )

    conflict_keys = [
        "metric",
        "tag",
        "start",
        "end",
        "filed"
    ]

    conflicting = (
        df.groupby(
            conflict_keys,
            dropna=False
        )["value"]
        .transform("nunique") > 1
    )

    conflicts = df.loc[conflicting].copy()

    if not conflicts.empty:

        conflict_records.append(conflicts)

    df = df.sort_values(
        [
            "filed",
            "end",
            "priority",
            "accession"
        ]
    ).reset_index(drop=True)

    path = CLEANED / f"{ticker}_sec_core_cleaned.csv"

    df.to_csv(path, index=False)

    cleaning_summary.append({
        "ticker": ticker,
        "original_records": original_count,
        "invalid_required_removed": invalid_required_count,
        "invalid_filing_removed": invalid_filing_count,
        "invalid_period_removed": invalid_period_count,
        "after_cutoff_removed": after_cutoff_count,
        "duplicates_removed": duplicates_removed,
        "conflicting_records": len(conflicts),
        "cleaned_records": len(df)
    })

    return path


def load_and_validate(ticker, path):

    df = pd.read_csv(
        path,
        parse_dates=[
            "start",
            "end",
            "filed",
            "available_date"
        ]
    )

    checks = {
        "missing_required_values": int(
            df[
                [
                    "metric",
                    "tag",
                    "end",
                    "filed",
                    "value",
                    "accession"
                ]
            ].isna().any(axis=1).sum()
        ),
        "invalid_numeric_values": int(
            (~np.isfinite(df["value"])).sum()
        ),
        "filing_before_period_end": int(
            (df["filed"] < df["end"]).sum()
        ),
        "invalid_reporting_period": int(
            (
                df["start"].notna() &
                (df["start"] > df["end"])
            ).sum()
        ),
        "missing_duration_start": int(
            (
                df["metric"].isin(
                    ["revenue", "net_income"]
                ) &
                df["start"].isna()
            ).sum()
        ),
        "incorrect_available_date": int(
            (
                df["available_date"] !=
                df["filed"] + pd.Timedelta(days=1)
            ).sum()
        ),
        "filings_after_cutoff": int(
            (df["filed"] > END_DATE).sum()
        ),
        "invalid_forms": int(
            (~df["form"].isin(FORMS)).sum()
        ),
        "invalid_units": int(
            (df["unit"] != "USD").sum()
        ),
        "duplicate_records": int(
            df.duplicated().sum()
        )
    }

    status = (
        "PASS"
        if not any(checks.values())
        else "FAIL"
    )

    validation_summary.append({
        "ticker": ticker,
        **checks,
        "status": status
    })

    if status == "FAIL":

        raise RuntimeError(
            f"SEC validation failed for {ticker}: {checks}"
        )

    return df


def latest_records(df, metric):

    selected = df[
        df["metric"] == metric
    ].copy()

    if selected.empty:
        return selected

    keys = (
        ["start", "end"]
        if metric in ["revenue", "net_income"]
        else ["end"]
    )

    selected = selected.sort_values(
        ["filed", "priority", "accession"],
        ascending=[False, True, True]
    )

    latest_filing = selected.groupby(
        keys,
        dropna=False
    )["filed"].transform("max")

    selected = selected.loc[
        selected["filed"] == latest_filing
    ].copy()

    best_priority = selected.groupby(
        keys,
        dropna=False
    )["priority"].transform("min")

    selected = selected.loc[
        selected["priority"] == best_priority
    ].copy()

    ambiguous = (
        selected.groupby(
            keys,
            dropna=False
        )["value"].transform("nunique") > 1
    )

    selected = selected.loc[
        ~ambiguous
    ].copy()

    return selected.drop_duplicates(
        subset=keys,
        keep="first"
    )


def record_provenance(
    ticker,
    trading_date,
    feature,
    role,
    record
):

    provenance.append({
        "ticker": ticker,
        "date": trading_date,
        "as_of_date": (
            trading_date - pd.Timedelta(days=1)
        ),
        "feature": feature,
        "role": role,
        "metric": record["metric"],
        "tag": record["tag"],
        "period_start": record["start"],
        "period_end": record["end"],
        "filed": record["filed"],
        "available_date": record["available_date"],
        "value": record["value"],
        "accession": record["accession"]
    })


def calculate_features(
    known,
    trading_date,
    ticker
):

    result = {
        feature: np.nan
        for feature in FEATURES
    }

    if known.empty:
        return result

    latest_filing = known.sort_values(
        ["filed", "accession"],
        ascending=[False, True]
    ).iloc[0]

    result["days_since_filing"] = (
        trading_date - latest_filing["filed"]
    ).days

    record_provenance(
        ticker,
        trading_date,
        "days_since_filing",
        "latest_core_metric_filing",
        latest_filing
    )

    revenue = latest_records(
        known, "revenue"
    )

    income = latest_records(
        known, "net_income"
    )

    assets = latest_records(
        known, "assets"
    )

    liabilities = latest_records(
        known, "liabilities"
    )

    revenue = revenue[
        revenue["duration"].between(350, 380)
    ]

    income = income[
        income["duration"].between(350, 380)
    ]

    if not revenue.empty:

        current = revenue.sort_values(
            "end",
            ascending=False
        ).iloc[0]

        current_value = current["value"]

        previous = revenue[
            (revenue["end"] < current["end"]) &
            (
                (current["end"] - revenue["end"])
                .dt.days.between(350, 380)
            )
        ]

        if not previous.empty:

            previous_record = previous.sort_values(
                "end",
                ascending=False
            ).iloc[0]

            previous_value = previous_record["value"]

            if previous_value > 0 and current_value > 0:

                result["revenue_growth_yoy"] = (
                    current_value / previous_value - 1
                )

                record_provenance(
                    ticker,
                    trading_date,
                    "revenue_growth_yoy",
                    "current_revenue",
                    current
                )

                record_provenance(
                    ticker,
                    trading_date,
                    "revenue_growth_yoy",
                    "previous_revenue",
                    previous_record
                )

        matching_income = income[
            (income["start"] == current["start"]) &
            (income["end"] == current["end"])
        ]

        if not matching_income.empty and current_value > 0:

            income_record = matching_income.iloc[0]

            result["profit_margin"] = (
                income_record["value"] / current_value
            )

            record_provenance(
                ticker,
                trading_date,
                "profit_margin",
                "revenue",
                current
            )

            record_provenance(
                ticker,
                trading_date,
                "profit_margin",
                "net_income",
                income_record
            )

    common_periods = (
        set(assets["end"]) &
        set(liabilities["end"])
    )

    if common_periods:

        latest_period = max(common_periods)

        asset_record = assets.loc[
            assets["end"] == latest_period
        ].iloc[0]

        liability_record = liabilities.loc[
            liabilities["end"] == latest_period
        ].iloc[0]

        total_assets = asset_record["value"]

        total_liabilities = liability_record["value"]

        if total_assets > 0 and total_liabilities >= 0:

            result["financial_leverage"] = (
                total_liabilities / total_assets
            )

            record_provenance(
                ticker,
                trading_date,
                "financial_leverage",
                "assets",
                asset_record
            )

            record_provenance(
                ticker,
                trading_date,
                "financial_leverage",
                "liabilities",
                liability_record
            )

    return result


def build_fundamentals(ticker):

    cleaned_path = extract_and_clean(ticker)

    records = load_and_validate(
        ticker,
        cleaned_path
    )

    prices = pd.read_csv(
        PRICES / f"{ticker}.csv"
    )

    prices.columns = [
        str(column).strip().lower()
        for column in prices.columns
    ]

    prices["date"] = pd.to_datetime(
        prices["date"],
        errors="raise"
    )

    dates = (
        prices.loc[
            prices["date"].between(
                START_DATE,
                END_DATE
            ),
            "date"
        ]
        .drop_duplicates()
        .sort_values()
    )

    if dates.empty:

        raise RuntimeError(
            f"No trading dates for {ticker}"
        )

    rows = []

    for trading_date in dates:

        known = records[
            records["available_date"] <= trading_date
        ]

        features = calculate_features(
            known,
            trading_date,
            ticker
        )

        rows.append({
            "ticker": ticker,
            "date": trading_date,
            **features
        })

    result = pd.DataFrame(rows)

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if result["date"].duplicated().any():

        raise RuntimeError(
            f"Duplicate trading dates for {ticker}"
        )

    invalid_filing_age = (
        result["days_since_filing"].notna() &
        (result["days_since_filing"] < 1)
    )

    if invalid_filing_age.any():

        raise RuntimeError(
            f"Invalid filing age for {ticker}"
        )

    path = OUTPUT / f"{ticker}_fundamentals.csv"

    result.to_csv(path, index=False)

    complete = result.dropna(
        subset=FEATURES
    )

    evaluation = result[
        result["date"] >= pd.Timestamp("2015-01-01")
    ]

    feature_summary.append({
        "ticker": ticker,
        "trading_dates": len(result),
        "complete_feature_dates": len(complete),
        "first_complete_date": complete["date"].min(),
        "last_complete_date": complete["date"].max(),
        "missing_revenue_growth": int(
            result["revenue_growth_yoy"].isna().sum()
        ),
        "missing_profit_margin": int(
            result["profit_margin"].isna().sum()
        ),
        "missing_financial_leverage": int(
            result["financial_leverage"].isna().sum()
        ),
        "missing_days_since_filing": int(
            result["days_since_filing"].isna().sum()
        ),
        "evaluation_dates": len(evaluation),
        "evaluation_complete_dates": len(
            evaluation.dropna(subset=FEATURES)
        )
    })

    print("\n" + "=" * 70)
    print(f"STOCK: {ticker}")
    print("=" * 70)

    print(f"Cleaned SEC records: {len(records):,}")
    print(f"Trading dates: {len(result):,}")
    print(f"Complete feature dates: {len(complete):,}")

    print("\nMissing feature values:")

    print(
        result[FEATURES].isna().sum().to_string()
    )

    print("\nFeature statistics:")

    print(
        result[FEATURES].describe().round(4).to_string()
    )

    print(f"\nCleaned records: {cleaned_path}")
    print(f"Fundamental features: {path}")


def main():

    print("SEC POINT-IN-TIME FUNDAMENTAL PIPELINE")

    for ticker in STOCKS:

        build_fundamentals(ticker)

    provenance_df = pd.DataFrame(provenance)

    temporal_checks = {
        "future_filings": int(
            (
                provenance_df["filed"] >
                provenance_df["as_of_date"]
            ).sum()
        ),
        "future_availability": int(
            (
                provenance_df["available_date"] >
                provenance_df["date"]
            ).sum()
        ),
        "future_reporting_periods": int(
            (
                provenance_df["period_end"] >
                provenance_df["as_of_date"]
            ).sum()
        ),
        "invalid_source_values": int(
            (
                ~np.isfinite(provenance_df["value"])
            ).sum()
        )
    }

    cleaning_df = pd.DataFrame(
        cleaning_summary
    )

    validation_df = pd.DataFrame(
        validation_summary
    )

    feature_df = pd.DataFrame(
        feature_summary
    )

    cleaning_df.to_csv(
        AUDIT / "sec_core_cleaning_summary.csv",
        index=False
    )

    validation_df.to_csv(
        AUDIT / "sec_core_validation_summary.csv",
        index=False
    )

    feature_df.to_csv(
        AUDIT / "sec_fundamental_coverage.csv",
        index=False
    )

    provenance_df.to_csv(
        AUDIT / "sec_fundamental_provenance.csv",
        index=False
    )

    pd.DataFrame(
        list(temporal_checks.items()),
        columns=["check", "errors"]
    ).to_csv(
        AUDIT / "sec_fundamental_temporal_validation.csv",
        index=False
    )

    if conflict_records:

        pd.concat(
            conflict_records,
            ignore_index=True
        ).to_csv(
            AUDIT / "sec_core_conflicting_records.csv",
            index=False
        )

    else:

        pd.DataFrame(
            columns=[
                "ticker",
                "metric",
                "tag",
                "start",
                "end",
                "filed",
                "value",
                "accession"
            ]
        ).to_csv(
            AUDIT / "sec_core_conflicting_records.csv",
            index=False
        )

    print("\n" + "=" * 100)
    print("SEC CLEANING SUMMARY")
    print("=" * 100)

    print(cleaning_df.to_string(index=False))

    print("\n" + "=" * 100)
    print("SEC VALIDATION SUMMARY")
    print("=" * 100)

    print(validation_df.to_string(index=False))

    print("\n" + "=" * 100)
    print("SEC FUNDAMENTAL FEATURE COVERAGE")
    print("=" * 100)

    print(feature_df.to_string(index=False))

    print("\n" + "=" * 100)
    print("SEC TEMPORAL VALIDATION")
    print("=" * 100)

    for check, errors in temporal_checks.items():

        print(f"{check}: {errors}")

    print(
        f"\nFeature provenance records: "
        f"{len(provenance_df):,}"
    )

    if any(temporal_checks.values()):

        raise SystemExit(
            "SEC temporal validation failed."
        )

    print("\nAll SEC temporal validation checks passed.")

    print("\nSEC FUNDAMENTAL PIPELINE COMPLETED")


if __name__ == "__main__":
    main()