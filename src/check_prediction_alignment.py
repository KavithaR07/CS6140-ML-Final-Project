from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

models = ["ridge", "random_forest", "adaboost"]
stocks = ["BRK-B", "PEP", "TSLA"]

frames = {}

for model in models:
    data = pd.read_csv(
        ROOT / "results" / model / "predictions.csv",
        parse_dates=["date", "target_date"]
    )

    frames[model] = data[
        (data["feature_set"] == "V3 core")
        & (data["version"] == "base")
    ]

for ticker in stocks:
    print(f"\nStock: {ticker}")

    reference = frames["ridge"][
        frames["ridge"]["ticker"] == ticker
    ].sort_values("date").reset_index(drop=True)

    for model in ["random_forest", "adaboost"]:
        current = frames[model][
            frames[model]["ticker"] == ticker
        ].sort_values("date").reset_index(drop=True)

        print(f"\nRidge vs {model}")
        print("Rows:", len(reference), len(current))
        print("Dates match:", reference["date"].equals(current["date"]))
        print("Target dates match:", reference["target_date"].equals(current["target_date"]))

        difference = (
            reference["actual_return"]
            - current["actual_return"]
        ).abs()

        print("Maximum absolute difference:", difference.max())
        print("Mean absolute difference:", difference.mean())
        print("Differences above 1e-12:", (difference > 1e-12).sum())
        print("Differences above 1e-8:", (difference > 1e-8).sum())
        print("Differences above 1e-6:", (difference > 1e-6).sum())

        print(
            "Direction mismatches:",
            (
                (reference["actual_return"] > 0)
                != (current["actual_return"] > 0)
            ).sum()
        )

        details = pd.DataFrame({
            "date": reference["date"],
            "ridge_actual": reference["actual_return"],
            "ensemble_actual": current["actual_return"],
            "difference": difference
        })

        print(
            details.nlargest(3, "difference").to_string(index=False)
        )