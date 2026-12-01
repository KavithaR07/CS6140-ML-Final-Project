from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from features import load_table, stock_features, macro_features
from ridge_baseline import VARIATIONS, PercentileClipper, clip_labels

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FUNDAMENTALS = ROOT / "data" / "processed" / "fundamentals"

STOCKS = ["BRK-B", "PEP", "TSLA"]
TEST_YEARS = range(2015, 2027)
VALIDATION_DAYS = 252
RANDOM_STATE = 42

EXCLUDED_FEATURES = {
    "attention",
    "report_before_next_close"
}

SEC_FEATURES = [
    "revenue_growth_yoy",
    "profit_margin",
    "financial_leverage",
    "days_since_filing"
]

STOCK_FEATURES = [
    "gap_overnight",
    "ret_days2to5",
    "vol_21d",
    "volume_vs_20d",
    "days_to_next_session"
]

MARKET_FEATURES = [
    "vix",
    "vix_chg_5d",
    "vix_minus_realized",
    "sp500_ret_1d",
    "sp500_ret_21d",
    "baa_spread_chg_21d",
    "yield10_chg_21d",
    "curve_slope",
    "dollar_chg_21d",
    "oil_chg_21d",
    "claims_chg_4w"
]

PARAMETER_GRID = [
    {"max_depth": 3, "min_samples_leaf": 20},
    {"max_depth": 5, "min_samples_leaf": 20},
    {"max_depth": 5, "min_samples_leaf": 50},
    {"max_depth": 8, "min_samples_leaf": 50}
]


def get_feature_sets():
    feature_sets = {}
    seen = set()

    for name, variation in VARIATIONS.items():
        features = [
            feature for feature in variation[0]
            if feature not in EXCLUDED_FEATURES
        ]

        signature = tuple(sorted(features))

        if signature in seen:
            continue

        seen.add(signature)

        feature_sets[name] = features

    feature_sets.update({
        "A_stock": STOCK_FEATURES,
        "B_stock_sec": STOCK_FEATURES + SEC_FEATURES,
        "C_stock_market": STOCK_FEATURES + MARKET_FEATURES,
        "D_stock_market_sec": (
            STOCK_FEATURES
            + MARKET_FEATURES
            + SEC_FEATURES
        )
    })

    return feature_sets


FEATURE_SETS = get_feature_sets()


def build_dataset(ticker, macro):
    table = load_table(ticker).copy()
    stock = stock_features(ticker).copy()
    macro = macro.copy()

    fund = pd.read_csv(
        FUNDAMENTALS / f"{ticker}_fundamentals.csv",
        parse_dates=["date"]
    )

    table["date"] = pd.to_datetime(table["date"])
    stock["date"] = pd.to_datetime(stock["date"])
    macro["date"] = pd.to_datetime(macro["date"])

    table = table.sort_values("date")
    table["target_date"] = table["date"].shift(-1)

    data = stock.merge(
        macro,
        on="date",
        how="left",
        validate="one_to_one"
    )

    data = data.merge(
        table[["date", "ret_next", "target_date"]],
        on="date",
        how="left",
        validate="one_to_one"
    )

    data = data.merge(
        fund[["date"] + SEC_FEATURES],
        on="date",
        how="left",
        validate="one_to_one"
    )

    required = sorted({
        feature
        for features in FEATURE_SETS.values()
        for feature in features
    })

    required += ["ret_next", "target_date"]

    data = data.replace([np.inf, -np.inf], np.nan)

    return (
        data.dropna(subset=required)
        .sort_values("date")
        .reset_index(drop=True)
    )


def make_model(params):
    return RandomForestRegressor(
        n_estimators=100,
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=0.7,
        random_state=RANDOM_STATE,
        n_jobs=-1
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
                "min_samples_leaf": params[
                    "min_samples_leaf"
                ]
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


def calculate_metrics(data):
    actual = data["actual_return"].to_numpy()
    predicted = data["predicted_return"].to_numpy()
    baseline = data["baseline_return"].to_numpy()

    accuracy = np.mean(
        (actual > 0) == (predicted > 0)
    )

    always_up = np.mean(actual > 0)

    return {
        "observations": len(data),
        "directional_accuracy": accuracy,
        "always_up_accuracy": always_up,
        "accuracy_edge_pp": (
            accuracy - always_up
        ) * 100,
        "mae": np.mean(
            np.abs(actual - predicted)
        ),
        "rmse": np.sqrt(
            np.mean((actual - predicted) ** 2)
        ),
        "baseline_mae": np.mean(
            np.abs(actual - baseline)
        ),
        "no_change_mae": np.mean(
            np.abs(actual)
        )
    }


def summarize_results(predictions):
    rows = []

    periods = {
        "2015-2019": (2015, 2019),
        "2020-2026": (2020, 2026),
        "2015-2026": (2015, 2026)
    }

    for (ticker, variation), group in predictions.groupby(
        ["ticker", "variation"]
    ):
        for period, (start, end) in periods.items():
            selected = group[
                group["year"].between(start, end)
            ]

            if selected.empty:
                continue

            features = FEATURE_SETS[variation]

            rows.append({
                "ticker": ticker,
                "variation": variation,
                "period": period,
                "number_of_features": len(features),
                "features": ",".join(features),
                **calculate_metrics(selected)
            })

    return pd.DataFrame(rows)


def select_holdout(results):
    early = results[
        results["period"] == "2015-2019"
    ]

    winners = early.loc[
        early.groupby("ticker")[
            "directional_accuracy"
        ].idxmax()
    ][["ticker", "variation"]]

    holdout = results[
        results["period"] == "2020-2026"
    ]

    return winners.merge(
        holdout,
        on=["ticker", "variation"],
        how="inner"
    )


def compare_fundamentals(results):
    rows = []

    holdout = results[
        results["period"] == "2020-2026"
    ]

    comparisons = [
        ("A_stock", "B_stock_sec"),
        ("C_stock_market", "D_stock_market_sec")
    ]

    for ticker, group in holdout.groupby("ticker"):
        indexed = group.set_index("variation")

        for without_sec, with_sec in comparisons:
            before = indexed.loc[without_sec]
            after = indexed.loc[with_sec]

            rows.append({
                "ticker": ticker,
                "without_sec": without_sec,
                "with_sec": with_sec,
                "accuracy_without_sec": before[
                    "directional_accuracy"
                ],
                "accuracy_with_sec": after[
                    "directional_accuracy"
                ],
                "accuracy_change_pp": (
                    after["directional_accuracy"]
                    - before["directional_accuracy"]
                ) * 100,
                "mae_without_sec": before["mae"],
                "mae_with_sec": after["mae"],
                "mae_change": (
                    after["mae"] - before["mae"]
                )
            })

    return pd.DataFrame(rows)


def main():
    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "RANDOM FOREST WITH SEC FUNDAMENTALS",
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
        RESULTS / "random_forest_predictions.csv",
        index=False
    )

    importance.to_csv(
        RESULTS / "random_forest_feature_importance.csv",
        index=False
    )

    results.to_csv(
        RESULTS / "random_forest_results.csv",
        index=False
    )

    holdout.to_csv(
        RESULTS / "random_forest_holdout_results.csv",
        index=False
    )

    comparison.to_csv(
        RESULTS / "random_forest_sec_comparison.csv",
        index=False
    )

    print("\nRANDOM FOREST HOLDOUT RESULTS")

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

    print("\nRandom Forest evaluation completed.")


if __name__ == "__main__":
    main()