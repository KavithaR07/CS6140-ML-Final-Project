import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from feature_sets import (
    FEATURE_SETS,
    REGIME_BASE_SETS,
    CHECK_BASE_SET,
    regime_versions,
    check_versions
)

from shared import (
    STOCKS,
    PERIODS,
    PREDICTION_COLUMNS,
    load_dataset,
    load_regimes,
    add_regimes,
    walk_forward,
    tuning_split,
    score_table,
    compare
)


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def clip_features(X_train, X_other):
    lower = np.percentile(X_train, 1, axis=0)
    upper = np.percentile(X_train, 99, axis=0)

    return (
        np.clip(X_train, lower, upper),
        np.clip(X_other, lower, upper)
    )


def clip_labels(y):
    y = np.asarray(y, dtype=float)

    mean = np.mean(y)
    std = np.std(y, ddof=1)

    return np.clip(
        y,
        mean - 3 * std,
        mean + 3 * std
    )


def run_list():
    runs = [
        (name, "base", features, None)
        for name, (features, _) in FEATURE_SETS.items()
    ]

    for name in REGIME_BASE_SETS:
        versions = regime_versions(name)

        runs.extend([
            (
                name,
                "+ raw inputs",
                versions["+ raw inputs"],
                None
            ),
            (
                name,
                "+ regimes",
                versions["+ regimes"],
                3
            )
        ])

    versions = check_versions()

    runs.append((
        CHECK_BASE_SET,
        "+ regimes (2)",
        versions["+ regimes (2)"],
        2
    ))

    return runs


def fit_one_year(
    train,
    test,
    inner_train,
    val_data,
    features,
    make_model,
    parameter_grid
):
    assert not inner_train.empty
    assert not val_data.empty

    assert (
        inner_train["target_date"].max()
        < val_data["date"].min()
    )

    assert (
        train["target_date"].max()
        < test["date"].min()
    )

    for frame in (train, test, inner_train, val_data):
        if not np.isfinite(
            frame[features].to_numpy(dtype=float)
        ).all():
            raise ValueError("Invalid feature values.")

    X_inner = inner_train[features].to_numpy(dtype=float)
    X_val = val_data[features].to_numpy(dtype=float)

    y_inner = inner_train["ret_next"].to_numpy(dtype=float)
    y_val = val_data["ret_next"].to_numpy(dtype=float)

    X_inner, X_val = clip_features(
        X_inner,
        X_val
    )

    y_inner_clipped = clip_labels(y_inner)

    best_params = None
    best_error = np.inf

    for params in parameter_grid:
        model = make_model(params)

        model.fit(
            X_inner,
            y_inner_clipped
        )

        predictions = model.predict(X_val)

        error = np.mean(
            (predictions - y_val) ** 2
        )

        if error < best_error:
            best_error = error
            best_params = params.copy()

    if best_params is None:
        raise ValueError("Hyperparameter tuning failed.")

    X_train = train[features].to_numpy(dtype=float)
    X_test = test[features].to_numpy(dtype=float)

    y_train = train["ret_next"].to_numpy(dtype=float)

    X_train, X_test = clip_features(
        X_train,
        X_test
    )

    model = make_model(best_params)

    model.fit(
        X_train,
        clip_labels(y_train)
    )

    predictions = model.predict(X_test)

    return (
        model,
        predictions,
        best_params,
        best_error,
        len(inner_train)
    )


def run_one(
    data,
    ticker,
    model_name,
    feature_set,
    version,
    features,
    k,
    regimes,
    make_model,
    parameter_grid,
    smoke=False
):
    predictions = []
    fits = []
    importance = []

    for year, train, test in walk_forward(data):

        if smoke and year != 2015:
            continue

        inner_train, val_data = tuning_split(
            train,
            year
        )

        if k is not None:

            inner_train = add_regimes(
                inner_train,
                regimes[k],
                year - 1,
                k
            )

            val_data = add_regimes(
                val_data,
                regimes[k],
                year - 1,
                k
            )

            train = add_regimes(
                train,
                regimes[k],
                year,
                k
            )

            test = add_regimes(
                test,
                regimes[k],
                year,
                k
            )

        assert train["date"].is_monotonic_increasing
        assert test["date"].is_monotonic_increasing
        assert inner_train["date"].is_monotonic_increasing
        assert val_data["date"].is_monotonic_increasing

        assert (
            train["target_date"].max()
            < test["date"].min()
        )

        assert (
            inner_train["target_date"].max()
            < pd.Timestamp(f"{year - 1}-01-01")
        )

        assert (
            val_data["date"].dt.year == year - 1
        ).all()

        model, predicted, params, mse, inner_rows = (
            fit_one_year(
                train,
                test,
                inner_train,
                val_data,
                features,
                make_model,
                parameter_grid
            )
        )

        predictions.append(pd.DataFrame({
            "ticker": ticker,
            "model": model_name,
            "feature_set": feature_set,
            "version": version,
            "date": test["date"].to_numpy(),
            "target_date": test["target_date"].to_numpy(),
            "actual_return": test["ret_next"].to_numpy(),
            "predicted_return": predicted,
            "train_mean": train["ret_next"].mean()
        }))

        fits.append({
            "ticker": ticker,
            "model": model_name,
            "feature_set": feature_set,
            "version": version,
            "test_year": year,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_start": train["date"].min(),
            "train_end": train["date"].max(),
            "inner_train_rows": inner_rows,
            "tuning_fit_rows": inner_rows,
            "tuning_check_rows": len(val_data),
            "tuning_year": year - 1,
            "tuning_gmm_year": year - 1 if k is not None else None,
            "final_gmm_year": year if k is not None else None,
            "validation_mse": mse,
            **params
        })

        importance.append(pd.DataFrame({
            "ticker": ticker,
            "model": model_name,
            "feature_set": feature_set,
            "version": version,
            "test_year": year,
            "feature": features,
            "importance": model.feature_importances_
        }))

        print(
            f"{ticker} | {model_name} | "
            f"{feature_set} | {version} | "
            f"{year} | {params}",
            flush=True
        )

    return (
        pd.concat(predictions, ignore_index=True),
        pd.DataFrame(fits),
        pd.concat(importance, ignore_index=True)
    )


def paired_comparison(a, b):
    a = a.sort_values("date").reset_index(drop=True)
    b = b.sort_values("date").reset_index(drop=True)

    if len(a) != len(b):
        raise ValueError(
            "Comparison has unequal prediction counts."
        )

    if not a["date"].equals(b["date"]):
        raise ValueError(
            "Comparison dates do not match."
        )

    if not a["target_date"].equals(b["target_date"]):
        raise ValueError(
            "Comparison target dates do not match."
        )

    if not np.allclose(
        a["actual_return"],
        b["actual_return"]
    ):
        raise ValueError(
            "Comparison actual returns do not match."
        )

    return compare(a, b)


def compare_versions(predictions):
    rows = []

    for (ticker, feature_set), group in (
        predictions.groupby(["ticker", "feature_set"])
    ):
        base = group[group["version"] == "base"]

        for version in group["version"].unique():

            if version == "base":
                continue

            other = group[group["version"] == version]

            for period, (first, last) in PERIODS.items():

                a = base[
                    base["date"].dt.year.between(first, last)
                ]

                b = other[
                    other["date"].dt.year.between(first, last)
                ]

                if a.empty or b.empty:
                    continue

                rows.append({
                    "ticker": ticker,
                    "model": group["model"].iloc[0],
                    "feature_set": feature_set,
                    "version": version,
                    "vs": "base",
                    "period": period,
                    **paired_comparison(a, b)
                })

                if version == "+ regimes":

                    raw = group[
                        (group["version"] == "+ raw inputs")
                        & group["date"].dt.year.between(
                            first, last
                        )
                    ]

                    if not raw.empty:
                        rows.append({
                            "ticker": ticker,
                            "model": group["model"].iloc[0],
                            "feature_set": feature_set,
                            "version": version,
                            "vs": "+ raw inputs",
                            "period": period,
                            **paired_comparison(raw, b)
                        })

    return pd.DataFrame(rows)


def compare_fundamentals(predictions):
    rows = []

    pairs = [
        ("V3 core", "S1 core + SEC"),
        (
            "M3 core + all macro",
            "S2 core + all macro + SEC"
        )
    ]

    for ticker, group in predictions.groupby("ticker"):

        for base_name, sec_name in pairs:

            base = group[
                (group["feature_set"] == base_name)
                & (group["version"] == "base")
            ]

            sec = group[
                (group["feature_set"] == sec_name)
                & (group["version"] == "base")
            ]

            for period, (first, last) in PERIODS.items():

                a = base[
                    base["date"].dt.year.between(first, last)
                ]

                b = sec[
                    sec["date"].dt.year.between(first, last)
                ]

                if a.empty or b.empty:
                    continue

                rows.append({
                    "ticker": ticker,
                    "model": group["model"].iloc[0],
                    "base_feature_set": base_name,
                    "sec_feature_set": sec_name,
                    "period": period,
                    **paired_comparison(a, b)
                })

    return pd.DataFrame(rows)


def additional_metrics(predictions):
    rows = []

    columns = [
        "ticker",
        "model",
        "feature_set",
        "version"
    ]

    for keys, group in predictions.groupby(columns):

        for period, (first, last) in PERIODS.items():

            data = group[
                group["date"].dt.year.between(first, last)
            ]

            if data.empty:
                continue

            actual = data["actual_return"].to_numpy()
            predicted = data["predicted_return"].to_numpy()

            rows.append({
                **dict(zip(columns, keys)),
                "period": period,
                "rmse": np.sqrt(
                    np.mean((actual - predicted) ** 2)
                ),
                "no_change_mae": np.mean(
                    np.abs(actual)
                )
            })

    return pd.DataFrame(rows)


def validate_predictions(predictions, expected_runs):
    keys = [
        "ticker",
        "model",
        "feature_set",
        "version",
        "date"
    ]

    if predictions.duplicated(keys).any():
        raise ValueError(
            "Duplicate prediction records."
        )

    numeric = [
        "actual_return",
        "predicted_return",
        "train_mean"
    ]

    if not np.isfinite(
        predictions[numeric].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite prediction values."
        )

    if not (
        predictions["target_date"] > predictions["date"]
    ).all():
        raise ValueError(
            "Invalid target dates."
        )

    for ticker, group in predictions.groupby("ticker"):

        reference = None
        count = 0

        for _, run in group.groupby([
            "feature_set",
            "version"
        ]):
            dates = run.sort_values("date")[
                ["date", "target_date", "actual_return"]
            ].reset_index(drop=True)

            if reference is None:
                reference = dates

            elif not dates.equals(reference):
                raise ValueError(
                    f"Inconsistent evaluation rows: {ticker}"
                )

            count += 1

        if count != expected_runs:
            raise ValueError(
                f"Unexpected configuration count: {ticker}"
            )

    print(
        "\nPrediction validation passed.",
        flush=True
    )


def run_model(
    model_name,
    make_model,
    parameter_grid
):
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    runs = run_list()
    stocks = STOCKS

    if args.smoke:
        stocks = ["PEP"]

        runs = [
            run for run in runs
            if run[0] == CHECK_BASE_SET
        ]

        out = RESULTS / "smoke" / model_name

    else:
        out = RESULTS / model_name

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    regimes = {
        3: load_regimes(3),
        2: load_regimes(2)
    }

    all_predictions = []
    all_fits = []
    all_importance = []

    print(
        f"\nModel: {model_name}",
        flush=True
    )

    print(
        f"Configurations: {len(runs)}",
        flush=True
    )

    for ticker in stocks:

        data = load_dataset(ticker)

        print(
            f"\n{ticker}: {len(data)} observations",
            flush=True
        )

        for feature_set, version, features, k in runs:

            p, f, i = run_one(
                data,
                ticker,
                model_name,
                feature_set,
                version,
                features,
                k,
                regimes,
                make_model,
                parameter_grid,
                smoke=args.smoke
            )

            all_predictions.append(p)
            all_fits.append(f)
            all_importance.append(i)

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )[PREDICTION_COLUMNS]

    fits = pd.concat(
        all_fits,
        ignore_index=True
    )

    importance = pd.concat(
        all_importance,
        ignore_index=True
    )

    validate_predictions(
        predictions,
        len(runs)
    )

    predictions.to_csv(
        out / "predictions.csv",
        index=False
    )

    fits.to_csv(
        out / "fits.csv",
        index=False
    )

    importance.to_csv(
        out / "feature_importance.csv",
        index=False
    )

    if args.smoke:
        print("\nSmoke test completed successfully.")
        print(f"Predictions: {len(predictions)}")
        print(f"Annual fits: {len(fits)}")
        print(f"Output: {out}")
        return

    scores = score_table(predictions)

    metrics = additional_metrics(predictions)

    scores = scores.merge(
        metrics,
        on=[
            "ticker",
            "model",
            "feature_set",
            "version",
            "period"
        ],
        how="left",
        validate="one_to_one"
    )

    comparisons = compare_versions(predictions)

    sec_comparison = compare_fundamentals(
        predictions
    )

    scores.to_csv(
        out / "scores.csv",
        index=False
    )

    comparisons.to_csv(
        out / "comparisons.csv",
        index=False
    )

    sec_comparison.to_csv(
        out / "sec_comparison.csv",
        index=False
    )

    print("\nTraining completed successfully.")
    print(f"Predictions: {len(predictions)}")
    print(f"Annual fits: {len(fits)}")
    print(f"Output: {out}")