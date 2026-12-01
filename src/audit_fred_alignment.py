from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELING = ROOT / "data" / "processed" / "modeling"
CLEANED = ROOT / "data" / "processed" / "fred_cleaned"
OUTPUT = ROOT / "results" / "audit"

STOCKS = ["BRK-B", "PEP", "TSLA"]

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


def compare_indicator(table, ticker, indicator):
    files = list(CLEANED.glob(f"{indicator}_*.csv"))

    if len(files) != 1:
        raise ValueError(
            f"Expected one cleaned file for {indicator}: {files}"
        )

    cleaned = pd.read_csv(
        files[0],
        parse_dates=["available_date"]
    )

    cleaned = cleaned.sort_values("available_date")

    assert not cleaned["available_date"].duplicated().any()

    cleaned = cleaned[
        ["available_date", indicator]
    ].rename(columns={
        indicator: "conservative_value"
    })

    original = table[
        ["date", indicator]
    ].rename(columns={
        indicator: "original_value"
    })

    original = original[
        original["date"] >= cleaned["available_date"].min()
    ].sort_values("date")

    merged = pd.merge_asof(
        original,
        cleaned,
        left_on="date",
        right_on="available_date",
        direction="backward"
    )

    missing = int(
        merged[
            ["original_value", "conservative_value"]
        ].isna().any(axis=1).sum()
    )

    valid = merged.dropna(
        subset=["original_value", "conservative_value"]
    ).copy()

    difference = (
        valid["original_value"]
        - valid["conservative_value"]
    ).abs()

    changed = ~np.isclose(
        valid["original_value"],
        valid["conservative_value"],
        rtol=0,
        atol=1e-10
    )

    evaluation = valid["date"] >= pd.Timestamp("2015-01-01")

    evaluation_count = int(evaluation.sum())

    evaluation_changed = int(
        (changed & evaluation).sum()
    )

    return {
        "ticker": ticker,
        "indicator": indicator,
        "compared_rows": len(valid),
        "missing_comparisons": missing,
        "different_values": int(changed.sum()),
        "different_pct": 100 * changed.mean(),
        "mean_abs_difference": difference.mean(),
        "max_abs_difference": difference.max(),
        "evaluation_rows": evaluation_count,
        "evaluation_differences": evaluation_changed,
        "evaluation_difference_pct": (
            100 * evaluation_changed / evaluation_count
            if evaluation_count else np.nan
        )
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    rows = []

    print("FRED NUMERICAL ALIGNMENT AUDIT")

    for ticker in STOCKS:
        table = pd.read_csv(
            MODELING / f"{ticker}.csv",
            parse_dates=["date"]
        )

        print("\n" + "=" * 60)
        print("COMPANY:", ticker)

        for indicator in INDICATORS:
            result = compare_indicator(
                table,
                ticker,
                indicator
            )

            rows.append(result)

        summary = pd.DataFrame(
            [row for row in rows if row["ticker"] == ticker]
        )

        print(
            summary.drop(columns="ticker")
            .round(4)
            .to_string(index=False)
        )

    results = pd.DataFrame(rows)

    output_file = OUTPUT / "fred_alignment_comparison.csv"

    results.to_csv(output_file, index=False)

    print("\n" + "=" * 60)
    print("TOTAL COMPARISONS:", len(results))
    print("TOTAL MISSING COMPARISONS:",
          results["missing_comparisons"].sum())
    print("TOTAL DIFFERENT VALUES:",
          results["different_values"].sum())
    print("\nFRED ALIGNMENT AUDIT COMPLETED")
    print("Saved to:", output_file)


if __name__ == "__main__":
    main()