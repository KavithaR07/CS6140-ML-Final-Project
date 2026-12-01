from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results"
OUTPUT = ROOT / "results" / "cleaned"

MODELS = ["random_forest", "adaboost"]

LABEL_MAP = {
    "V3 core (6)": "V3 core (5)",
    "V4 core, attention instead of volume (6)": "V4 core without volume (4)",
    "V5 core, quarter trend instead of reversal (6)": "V5 core, quarter trend instead of reversal (5)",
    "V7 all stock features (17)": "V7 all retained stock features (15)",
    "M1 core + market macro (12)": "M1 core + market macro (11)",
    "M2 core + rates and economy (11)": "M2 core + rates and economy (10)",
    "M3 core + all macro (17)": "M3 core + all macro (16)"
}

REDUNDANT = {
    "V3 core (6)",
    "M3 core + all macro (17)"
}


def clean_variations(data):
    data = data.copy()

    if "variation" in data.columns:
        data = data[
            ~data["variation"].isin(REDUNDANT)
        ].copy()

        data["variation"] = data["variation"].replace(
            LABEL_MAP
        )

    return data


def select_holdout(results):
    early = results[
        results["period"] == "2015-2019"
    ].copy()

    late = results[
        results["period"] == "2020-2026"
    ].copy()

    winners = early.sort_values(
        ["ticker", "directional_accuracy", "variation"],
        ascending=[True, False, True]
    ).drop_duplicates("ticker")

    winners = winners[["ticker", "variation"]]

    return winners.merge(
        late,
        on=["ticker", "variation"],
        how="inner",
        validate="one_to_one"
    )


def process_model(model):
    print("\n" + "=" * 60)
    print(model.upper())

    predictions = pd.read_csv(
        SOURCE / f"{model}_predictions.csv"
    )

    importance = pd.read_csv(
        SOURCE / f"{model}_feature_importance.csv"
    )

    results = pd.read_csv(
        SOURCE / f"{model}_results.csv"
    )

    old_holdout = pd.read_csv(
        SOURCE / f"{model}_holdout_results.csv"
    )

    comparison = pd.read_csv(
        SOURCE / f"{model}_sec_comparison.csv"
    )

    original_count = len(predictions)

    predictions = clean_variations(predictions)
    importance = clean_variations(importance)
    results = clean_variations(results)

    holdout = select_holdout(results)

    assert predictions["variation"].nunique() == 11
    assert len(predictions) == 97779
    assert len(holdout) == 3

    assert not predictions.duplicated(
        subset=["ticker", "variation", "date"]
    ).any()

    predictions.to_csv(
        OUTPUT / f"{model}_predictions.csv",
        index=False
    )

    importance.to_csv(
        OUTPUT / f"{model}_feature_importance.csv",
        index=False
    )

    results.to_csv(
        OUTPUT / f"{model}_results.csv",
        index=False
    )

    holdout.to_csv(
        OUTPUT / f"{model}_holdout_results.csv",
        index=False
    )

    comparison.to_csv(
        OUTPUT / f"{model}_sec_comparison.csv",
        index=False
    )

    print("Original predictions:", original_count)
    print("Cleaned predictions:", len(predictions))
    print("Redundant predictions removed:",
          original_count - len(predictions))
    print("Unique configurations:",
          predictions["variation"].nunique())
    print("Duplicate prediction rows:", 0)

    columns = [
        "ticker",
        "variation",
        "directional_accuracy",
        "always_up_accuracy",
        "accuracy_edge_pp"
    ]

    print("\nORIGINAL HOLDOUT RESULTS")
    print(
        old_holdout[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nCLEANED HOLDOUT RESULTS")
    print(
        holdout[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nRETAINED CONFIGURATIONS")

    counts = results[
        results["period"] == "2015-2026"
    ][["variation", "number_of_features"]]

    print(
        counts.drop_duplicates()
        .sort_values("variation")
        .to_string(index=False)
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    for model in MODELS:
        process_model(model)

    print("\nMODEL RESULTS CLEANUP COMPLETED")
    print("Output directory:", OUTPUT)
    print("Original results preserved.")


if __name__ == "__main__":
    main()