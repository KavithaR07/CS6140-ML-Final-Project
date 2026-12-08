import numpy as np
import pandas as pd

from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor

from features import macro_features
from ridge_baseline import PercentileClipper, clip_labels

from random_forest import (
    RESULTS,
    STOCKS,
    TEST_YEARS,
    VALIDATION_DAYS,
    RANDOM_STATE,
    FEATURE_SETS,
    build_dataset,
    summarize_results,
    select_holdout,
    compare_fundamentals
)

PARAMETER_GRID = [
    {"max_depth": 2, "learning_rate": 0.01},
    {"max_depth": 2, "learning_rate": 0.1},
    {"max_depth": 3, "learning_rate": 0.01},
    {"max_depth": 3, "learning_rate": 0.1}
]


def make_model(params):
    tree = DecisionTreeRegressor(
        max_depth=params["max_depth"],
        min_samples_leaf=20,
        random_state=RANDOM_STATE
    )

    return AdaBoostRegressor(
        estimator=tree,
        n_estimators=100,
        learning_rate=params["learning_rate"],
        loss="linear",
        random_state=RANDOM_STATE
    )


def fit_one_year(train, features):
    validation = train.iloc[-VALIDATION_DAYS:]

    validation_start = validation["date"].min()

    inner = train[
        train["target_date"] < validation_start
    ]

    X_inner = inner[features].to_numpy()
    y_inner = inner["ret_next"].to_numpy()

    X_val = validation[features].to_numpy()
    y_val = validation["ret_next"].to_numpy()

    clipper = PercentileClipper().fit(X_inner)

    X_inner = clipper.transform(X_inner)
    X_val = clipper.transform(X_val)

    best_error = np.inf
    best_params = None

    for params in PARAMETER_GRID:
        model = make_model(params)

        model.fit(
            X_inner,
            clip_labels(y_inner)
        )

        predicted = model.predict(X_val)

        error = np.mean(
            (predicted - y_val) ** 2
        )

        if error < best_error:
            best_error = error
            best_params = params

    X_train = train[features].to_numpy()
    y_train = train["ret_next"].to_numpy()

    final_clipper = PercentileClipper().fit(X_train)

    model = make_model(best_params)

    model.fit(
        final_clipper.transform(X_train),
        clip_labels(y_train)
    )

    return model, final_clipper, best_params


def walk_forward(data, ticker, variation, features):
    predictions = []
    importance = []

    for year in TEST_YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year + 1}-01-01")

        train = data[
            data["target_date"] < start
        ]

        test = data[
            (data["date"] >= start)
            & (data["date"] < end)
            & (data["target_date"] < end)
        ]

        if len(train) < 500 or test.empty:
            continue

        model, clipper, params = fit_one_year(
            train,
            features
        )

        X_test = clipper.transform(
            test[features].to_numpy()
        )

        actual = test["ret_next"].to_numpy()
        predicted = model.predict(X_test)

        baseline = train["ret_next"].mean()

        for date, target_date, a, p in zip(
            test["date"],
            test["target_date"],
            actual,
            predicted
        ):
            predictions.append({
                "ticker": ticker,
                "variation": variation,
                "date": date,
                "target_date": target_date,
                "year": year,
                "actual_return": a,
                "predicted_return": p,
                "baseline_return": baseline,
                "actual_up": int(a > 0),
                "predicted_up": int(p > 0),
                "max_depth": params["max_depth"],
                "learning_rate": params["learning_rate"]
            })

        for feature, value in zip(
            features,
            model.feature_importances_
        ):
            importance.append({
                "ticker": ticker,
                "variation": variation,
                "year": year,
                "feature": feature,
                "importance": value
            })

        accuracy = np.mean(
            (actual > 0) == (predicted > 0)
        )

        print(
            f"{ticker} | {variation} | {year} | "
            f"Train: {len(train)} | "
            f"Test: {len(test)} | "
            f"Accuracy: {accuracy:.4f}",
            flush=True
        )

    return predictions, importance


def main():
    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "ADABOOST WITH SEC FUNDAMENTALS",
        flush=True
    )

    macro = macro_features()

    all_predictions = []
    all_importance = []

    for ticker in STOCKS:
        data = build_dataset(ticker, macro)

        print("\n" + "=" * 60)
        print("Stock:", ticker)
        print("Complete observations:", len(data))
        print("Start date:", data["date"].min())
        print("End date:", data["date"].max())
        print("Feature sets:", len(FEATURE_SETS))

        for variation, features in FEATURE_SETS.items():
            predictions, importance = walk_forward(
                data,
                ticker,
                variation,
                features
            )

            all_predictions.extend(predictions)
            all_importance.extend(importance)

    predictions = pd.DataFrame(all_predictions)
    importance = pd.DataFrame(all_importance)

    results = summarize_results(predictions)
    holdout = select_holdout(results)
    comparison = compare_fundamentals(results)

    predictions.to_csv(
        RESULTS / "adaboost_predictions.csv",
        index=False
    )

    importance.to_csv(
        RESULTS / "adaboost_feature_importance.csv",
        index=False
    )

    results.to_csv(
        RESULTS / "adaboost_results.csv",
        index=False
    )

    holdout.to_csv(
        RESULTS / "adaboost_holdout_results.csv",
        index=False
    )

    comparison.to_csv(
        RESULTS / "adaboost_sec_comparison.csv",
        index=False
    )

    print("\nADABOOST HOLDOUT RESULTS")

    print(holdout[[
        "ticker",
        "variation",
        "directional_accuracy",
        "always_up_accuracy",
        "accuracy_edge_pp",
        "mae",
        "rmse",
        "no_change_mae"
    ]].round(6).to_string(index=False))

    print("\nSEC FUNDAMENTAL COMPARISON")

    print(
        comparison.round(6).to_string(index=False)
    )

    print("\nAdaBoost evaluation completed.")


if __name__ == "__main__":
    main()