from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "cleaned"
OUTPUT = ROOT / "results" / "cleaned"

MODELS = ["random_forest", "adaboost"]
STOCKS = ["BRK-B", "PEP", "TSLA"]

PERIODS = {
    "2015-2019": (2015, 2019),
    "2020-2026": (2020, 2026),
    "2015-2026": (2015, 2026)
}


def calculate_daily_ranking(predictions):
    rows = []

    for (variation, date), group in predictions.groupby(
        ["variation", "date"]
    ):
        if len(group) != len(STOCKS):
            continue

        if set(group["ticker"]) != set(STOCKS):
            continue

        if group["target_date"].nunique() != 1:
            continue

        actual = group["actual_return"]
        predicted = group["predicted_return"]

        if actual.nunique() < 2 or predicted.nunique() < 2:
            correlation = np.nan
        else:
            correlation = actual.corr(
                predicted,
                method="spearman"
            )

        rows.append({
            "variation": variation,
            "date": date,
            "year": date.year,
            "stocks": len(group),
            "rank_correlation": correlation
        })

    return pd.DataFrame(rows)


def summarize_ranking(daily):
    rows = []

    for variation, group in daily.groupby("variation"):
        for period, (start, end) in PERIODS.items():
            selected = group[
                group["year"].between(start, end)
            ]

            correlations = selected[
                "rank_correlation"
            ].dropna()

            rows.append({
                "variation": variation,
                "period": period,
                "total_days": len(selected),
                "valid_days": len(correlations),
                "undefined_days": (
                    len(selected) - len(correlations)
                ),
                "mean_rank_correlation": correlations.mean(),
                "median_rank_correlation": correlations.median(),
                "positive_correlation_pct": (
                    100 * (correlations > 0).mean()
                ),
                "negative_correlation_pct": (
                    100 * (correlations < 0).mean()
                )
            })

    return pd.DataFrame(rows)


def process_model(model):
    predictions = pd.read_csv(
        SOURCE / f"{model}_predictions.csv",
        parse_dates=["date", "target_date"]
    )

    assert not predictions.duplicated(
        ["ticker", "variation", "date"]
    ).any()

    daily = calculate_daily_ranking(predictions)
    summary = summarize_ranking(daily)

    assert daily["variation"].nunique() == 11
    assert len(summary) == 33

    valid = daily["rank_correlation"].dropna()

    assert valid.between(
        -1.00000001, 1.00000001
    ).all()

    daily.to_csv(
        OUTPUT / f"{model}_daily_ranking.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT / f"{model}_ranking_summary.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print(model.upper())
    print("Daily ranking records:", len(daily))
    print("Valid correlations:", len(valid))
    print("Undefined correlations:",
          daily["rank_correlation"].isna().sum())
    print("Summary records:", len(summary))

    holdout = summary[
        summary["period"] == "2020-2026"
    ].sort_values(
        "mean_rank_correlation",
        ascending=False
    )

    print("\nHOLDOUT CROSS-STOCK RANKING")

    print(
        holdout[
            [
                "variation",
                "valid_days",
                "undefined_days",
                "mean_rank_correlation",
                "positive_correlation_pct"
            ]
        ].round(6).to_string(index=False)
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("CROSS-STOCK RANKING EVALUATION")

    for model in MODELS:
        process_model(model)

    print("\nCROSS-STOCK RANKING COMPLETED")
    print("Results saved to:", OUTPUT)


if __name__ == "__main__":
    main()