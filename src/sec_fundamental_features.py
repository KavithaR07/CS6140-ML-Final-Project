import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEC = ROOT / "data" / "raw" / "sec" / "companyfacts"
MODELING = ROOT / "data" / "processed" / "modeling"
OUTPUT = ROOT / "data" / "processed" / "fundamentals"

STOCKS = ["BRK-B", "PEP", "TSLA"]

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


def extract_records(ticker):
    with open(SEC / f"{ticker}.json", encoding="utf-8") as file:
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

                if not item.get("filed") or not item.get("end"):
                    continue

                records.append({
                    "metric": metric,
                    "tag": tag,
                    "priority": priority,
                    "start": item.get("start"),
                    "end": item.get("end"),
                    "filed": item.get("filed"),
                    "value": item.get("val"),
                    "form": item.get("form"),
                    "accession": item.get("accn")
                })

    df = pd.DataFrame(records)

    for col in ["start", "end", "filed"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    df = df.dropna(subset=["end", "filed", "value"])
    df = df[df["filed"] >= df["end"]]
    df = df[np.isfinite(df["value"])]

    df["duration"] = (df["end"] - df["start"]).dt.days + 1

    df = df.drop_duplicates()

    return df.sort_values(
        ["filed", "end", "priority"]
    ).reset_index(drop=True)


def latest_records(df, metric):
    selected = df[df["metric"] == metric].copy()

    if selected.empty:
        return selected

    selected = selected.sort_values(
        ["filed", "priority"],
        ascending=[False, True]
    )

    keys = ["start", "end"] if metric in [
        "revenue", "net_income"
    ] else ["end"]

    return selected.drop_duplicates(
        subset=keys,
        keep="first"
    )


def calculate_features(known, trading_date):
    result = {
        "revenue_growth_yoy": np.nan,
        "profit_margin": np.nan,
        "financial_leverage": np.nan,
        "days_since_filing": np.nan
    }

    if known.empty:
        return result

    result["days_since_filing"] = (
        trading_date - known["filed"].max()
    ).days

    revenue = latest_records(known, "revenue")
    income = latest_records(known, "net_income")
    assets = latest_records(known, "assets")
    liabilities = latest_records(known, "liabilities")

    revenue = revenue[
        revenue["duration"].between(350, 380)
    ]

    income = income[
        income["duration"].between(350, 380)
    ]

    if not revenue.empty:
        current = revenue.sort_values(
            "end", ascending=False
        ).iloc[0]

        current_value = current["value"]

        previous = revenue[
            (revenue["end"] < current["end"]) &
            ((current["end"] - revenue["end"]).dt.days
             .between(350, 380))
        ]

        if not previous.empty:
            previous_value = previous.sort_values(
                "end", ascending=False
            ).iloc[0]["value"]

            if previous_value > 0 and current_value > 0:
                result["revenue_growth_yoy"] = (
                    current_value / previous_value - 1
                )

        matching_income = income[
            (income["start"] == current["start"]) &
            (income["end"] == current["end"])
        ]

        if not matching_income.empty and current_value > 0:
            result["profit_margin"] = (
                matching_income.iloc[0]["value"] /
                current_value
            )

    balance = assets.merge(
        liabilities,
        on="end",
        suffixes=("_assets", "_liabilities")
    )

    if not balance.empty:
        latest = balance.sort_values(
            "end", ascending=False
        ).iloc[0]

        total_assets = latest["value_assets"]
        total_liabilities = latest["value_liabilities"]

        if total_assets > 0 and total_liabilities >= 0:
            result["financial_leverage"] = (
                total_liabilities / total_assets
            )

    return result


def build_fundamentals(ticker):
    records = extract_records(ticker)

    prices = pd.read_csv(
        MODELING / f"{ticker}.csv",
        parse_dates=["date"]
    )

    dates = (
        prices["date"]
        .dropna()
        .drop_duplicates()
        .sort_values()
    )

    rows = []

    for trading_date in dates:
        known = records[
            records["filed"] < trading_date
        ]

        features = calculate_features(
            known, trading_date
        )

        rows.append({
            "ticker": ticker,
            "date": trading_date,
            **features
        })

    result = pd.DataFrame(rows)

    result = result.replace(
        [np.inf, -np.inf], np.nan
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    path = OUTPUT / f"{ticker}_fundamentals.csv"

    result.to_csv(path, index=False)

    print("\n" + "=" * 60)
    print("Stock:", ticker)
    print("SEC records:", len(records))
    print("Trading days:", len(result))
    print("Start date:", result["date"].min())
    print("End date:", result["date"].max())
    print("\nMissing feature values:")
    print(result[FEATURES].isna().sum())
    print("\nFeature statistics:")
    print(result[FEATURES].describe().round(4))
    print("\nOutput:", path)


def main():
    print("SEC FUNDAMENTAL FEATURE ENGINEERING")

    for ticker in STOCKS:
        build_fundamentals(ticker)

    print("\nSEC FUNDAMENTAL FEATURES COMPLETED")


if __name__ == "__main__":
    main()