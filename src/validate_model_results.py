from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "cleaned"

MODELS = ["random_forest", "adaboost"]

KEYS = ["ticker", "variation", "date"]

PERIODS = {
    "2015-2019": (2015, 2019),
    "2020-2026": (2020, 2026),
    "2015-2026": (2015, 2026)
}


def validate_model(model):
    print("\n" + "=" * 60)
    print(model.upper())

    data = pd.read_csv(
        RESULTS / f"{model}_predictions.csv",
        parse_dates=["date", "target_date"]
    )

    results = pd.read_csv(
        RESULTS / f"{model}_results.csv"
    )

    checks = {
        "Incorrect total row count": int(len(data) != 97779),
        "Missing values": int(data.isna().sum().sum()),
        "Infinite values": int(
            np.isinf(data.select_dtypes(include="number"))
            .sum().sum()
        ),
        "Duplicate predictions": int(
            data.duplicated(KEYS).sum()
        ),
        "Invalid target dates": int(
            (data["target_date"] <= data["date"]).sum()
        ),
        "Incorrect evaluation years": int(
            (data["date"].dt.year != data["year"]).sum()
        ),
        "Cross-year target dates": int(
            (data["target_date"].dt.year != data["year"]).sum()
        ),
        "Incorrect actual direction labels": int(
            ((data["actual_return"] > 0).astype(int)
             != data["actual_up"]).sum()
        ),
        "Incorrect predicted direction labels": int(
            ((data["predicted_return"] > 0).astype(int)
             != data["predicted_up"]).sum()
        )
    }

    counts = data.groupby(
        ["ticker", "variation"]
    ).size()

    checks["Incorrect configuration counts"] = int(
        (counts != 2963).sum()
    ) + int(len(counts) != 33)

    date_errors = 0

    for ticker, group in data.groupby("ticker"):
        reference = None

        for variation, subset in group.groupby("variation"):
            dates = set(zip(
                subset["date"],
                subset["target_date"]
            ))

            if reference is None:
                reference = dates
            elif dates != reference:
                date_errors += 1

    checks["Inconsistent prediction date sets"] = date_errors

    actual_counts = data.groupby(
        ["ticker", "date"]
    )["actual_return"].nunique()

    checks["Inconsistent actual returns"] = int(
        (actual_counts > 1).sum()
    )

    metric_errors = 0

    for row in results.itertuples(index=False):
        start, end = PERIODS[row.period]

        subset = data[
            (data["ticker"] == row.ticker)
            & (data["variation"] == row.variation)
            & data["year"].between(start, end)
        ]

        actual = subset["actual_return"].to_numpy()
        predicted = subset["predicted_return"].to_numpy()
        baseline = subset["baseline_return"].to_numpy()

        accuracy = np.mean(
            (actual > 0) == (predicted > 0)
        )

        always_up = np.mean(actual > 0)

        metrics = {
            "observations": len(subset),
            "directional_accuracy": accuracy,
            "always_up_accuracy": always_up,
            "accuracy_edge_pp": (accuracy - always_up) * 100,
            "mae": np.mean(np.abs(actual - predicted)),
            "rmse": np.sqrt(
                np.mean((actual - predicted) ** 2)
            ),
            "baseline_mae": np.mean(
                np.abs(actual - baseline)
            ),
            "no_change_mae": np.mean(np.abs(actual))
        }

        for name, value in metrics.items():
            if not np.isclose(
                value,
                getattr(row, name),
                rtol=1e-8,
                atol=1e-10
            ):
                metric_errors += 1

    checks["Metric calculation mismatches"] = metric_errors

    print("Total predictions:", len(data))
    print("Companies:", data["ticker"].nunique())
    print("Configurations:", data["variation"].nunique())
    print("First prediction date:", data["date"].min())
    print("Last prediction date:", data["date"].max())

    print("\nVALIDATION CHECKS")

    for name, count in checks.items():
        print(f"{name}: {count}")

    passed = all(count == 0 for count in checks.values())

    print("\nMODEL VALIDATION:", "PASSED" if passed else "FAILED")

    return data, passed


def main():
    rf, rf_passed = validate_model("random_forest")
    ada, ada_passed = validate_model("adaboost")

    print("\n" + "=" * 60)
    print("CROSS-MODEL VALIDATION")

    columns = KEYS + [
        "target_date",
        "actual_return",
        "actual_up"
    ]

    rf_check = rf[columns].sort_values(KEYS).reset_index(drop=True)
    ada_check = ada[columns].sort_values(KEYS).reset_index(drop=True)

    same_dates = rf_check[
        KEYS + ["target_date"]
    ].equals(
        ada_check[KEYS + ["target_date"]]
    )

    same_returns = (
        len(rf_check) == len(ada_check)
        and np.allclose(
            rf_check["actual_return"],
            ada_check["actual_return"],
            rtol=1e-10,
            atol=1e-12
        )
    )

    same_labels = rf_check["actual_up"].equals(
        ada_check["actual_up"]
    )

    print("Matching prediction dates:", same_dates)
    print("Matching actual returns:", same_returns)
    print("Matching actual direction labels:", same_labels)

    passed = all([
        rf_passed,
        ada_passed,
        same_dates,
        same_returns,
        same_labels
    ])

    print(
        "\nFINAL VALIDATION:",
        "ALL CHECKS PASSED" if passed else "CHECKS FAILED"
    )


if __name__ == "__main__":
    main()