from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from shared import (
    STOCKS,
    PERIODS,
    score_table,
    compare,
    block_bootstrap_mean
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "final_analysis"

MODELS = ["ridge", "random_forest", "adaboost"]

GROUP = ["ticker", "model", "feature_set", "version"]

DEV = "2015-2019 (compare)"
CHECK = "2020-2026 (check)"

OUT.mkdir(parents=True, exist_ok=True)


def period_filter(data, period):
    first, last = PERIODS[period]
    return data[data["date"].dt.year.between(first, last)]


def load_predictions():
    frames = []

    for model in MODELS:
        path = RESULTS / model / "predictions.csv"

        data = pd.read_csv(
            path,
            parse_dates=["date", "target_date"]
        )

        data["model"] = model

        assert not data.duplicated(GROUP + ["date"]).any()
        assert (data["target_date"] > data["date"]).all()

        assert np.isfinite(
            data[
                [
                    "actual_return",
                    "predicted_return",
                    "train_mean"
                ]
            ].to_numpy()
        ).all()

        frames.append(data)

        print(f"{model}: {len(data):,} predictions loaded")

    return pd.concat(frames, ignore_index=True)


def common_configurations(predictions):
    configurations = []

    for model in MODELS:
        for ticker in STOCKS:
            part = predictions[
                (predictions["model"] == model)
                & (predictions["ticker"] == ticker)
            ]

            configurations.append(
                set(
                    zip(
                        part["feature_set"],
                        part["version"]
                    )
                )
            )

    common = set.intersection(*configurations)

    assert len(common) == 15

    return common


def filter_common(predictions, common):
    mask = [
        (feature_set, version) in common
        for feature_set, version in zip(
            predictions["feature_set"],
            predictions["version"]
        )
    ]

    return predictions.loc[mask].copy()


def validate_alignment(predictions):
    for ticker in STOCKS:
        stock = predictions[predictions["ticker"] == ticker]

        reference = None

        for _, group in stock.groupby(GROUP):
            current = group.sort_values("date").reset_index(drop=True)

            if reference is None:
                reference = current
                continue

            assert len(reference) == len(current)

            assert reference["date"].equals(current["date"])

            assert reference["target_date"].equals(
                current["target_date"]
            )

            assert np.allclose(
                reference["actual_return"],
                current["actual_return"],
                rtol=0,
                atol=1e-8
            )

            assert np.array_equal(
                reference["actual_return"].to_numpy() > 0,
                current["actual_return"].to_numpy() > 0
            )

    print("Cross-model prediction alignment passed")


def build_scores(predictions):
    scores = score_table(predictions)

    extra = []

    for key, group in predictions.groupby(GROUP):
        for period in PERIODS:
            part = period_filter(group, period)

            if part.empty:
                continue

            actual = part["actual_return"].to_numpy()
            predicted = part["predicted_return"].to_numpy()

            extra.append(
                {
                    **dict(zip(GROUP, key)),
                    "period": period,
                    "rmse": np.sqrt(
                        np.mean((actual - predicted) ** 2)
                    ),
                    "no_change_mae": np.mean(np.abs(actual))
                }
            )

    extra = pd.DataFrame(extra)

    return scores.merge(
        extra,
        on=GROUP + ["period"],
        validate="one_to_one"
    )


def select_configurations(scores):
    development = scores[scores["period"] == DEV].copy()

    development = development.sort_values(
        [
            "ticker",
            "model",
            "accuracy",
            "mae",
            "feature_set",
            "version"
        ],
        ascending=[
            True,
            True,
            False,
            True,
            True,
            True
        ]
    )

    selected = development.groupby(
        ["ticker", "model"],
        as_index=False
    ).head(1)

    return selected.reset_index(drop=True)


def selected_results(scores, selected):
    return scores.merge(
        selected[GROUP],
        on=GROUP,
        validate="many_to_one"
    )


def get_configuration(
    predictions,
    ticker,
    model,
    feature_set,
    version="base"
):
    return predictions[
        (predictions["ticker"] == ticker)
        & (predictions["model"] == model)
        & (predictions["feature_set"] == feature_set)
        & (predictions["version"] == version)
    ].copy()


def paired_compare(a, b):
    a = a.sort_values("date").reset_index(drop=True)
    b = b.sort_values("date").reset_index(drop=True)

    assert len(a) == len(b)
    assert a["date"].equals(b["date"])
    assert a["target_date"].equals(b["target_date"])

    assert np.allclose(
        a["actual_return"],
        b["actual_return"],
        rtol=0,
        atol=1e-8
    )

    assert np.array_equal(
        a["actual_return"].to_numpy() > 0,
        b["actual_return"].to_numpy() > 0
    )

    return compare(a, b)


def model_comparisons(predictions, common):
    rows = []

    for ticker in STOCKS:
        for feature_set, version in sorted(common):
            for model_a, model_b in combinations(MODELS, 2):
                a = get_configuration(
                    predictions,
                    ticker,
                    model_a,
                    feature_set,
                    version
                )

                b = get_configuration(
                    predictions,
                    ticker,
                    model_b,
                    feature_set,
                    version
                )

                for period in PERIODS:
                    rows.append(
                        {
                            "ticker": ticker,
                            "feature_set": feature_set,
                            "version": version,
                            "model_a": model_a,
                            "model_b": model_b,
                            "period": period,
                            **paired_compare(
                                period_filter(a, period),
                                period_filter(b, period)
                            )
                        }
                    )

    return pd.DataFrame(rows)


def selected_model_comparisons(predictions, selected):
    rows = []

    for ticker in STOCKS:
        for model_a, model_b in combinations(MODELS, 2):
            config_a = selected[
                (selected["ticker"] == ticker)
                & (selected["model"] == model_a)
            ].iloc[0]

            config_b = selected[
                (selected["ticker"] == ticker)
                & (selected["model"] == model_b)
            ].iloc[0]

            a = get_configuration(
                predictions,
                ticker,
                model_a,
                config_a["feature_set"],
                config_a["version"]
            )

            b = get_configuration(
                predictions,
                ticker,
                model_b,
                config_b["feature_set"],
                config_b["version"]
            )

            for period in PERIODS:
                rows.append(
                    {
                        "ticker": ticker,
                        "model_a": model_a,
                        "feature_set_a": config_a["feature_set"],
                        "version_a": config_a["version"],
                        "model_b": model_b,
                        "feature_set_b": config_b["feature_set"],
                        "version_b": config_b["version"],
                        "period": period,
                        **paired_compare(
                            period_filter(a, period),
                            period_filter(b, period)
                        )
                    }
                )

    return pd.DataFrame(rows)


def feature_comparisons(predictions, pairs):
    rows = []

    for ticker in STOCKS:
        for model in MODELS:
            for base_set, new_set in pairs:
                a = get_configuration(
                    predictions,
                    ticker,
                    model,
                    base_set
                )

                b = get_configuration(
                    predictions,
                    ticker,
                    model,
                    new_set
                )

                for period in PERIODS:
                    rows.append(
                        {
                            "ticker": ticker,
                            "model": model,
                            "base_feature_set": base_set,
                            "new_feature_set": new_set,
                            "period": period,
                            **paired_compare(
                                period_filter(a, period),
                                period_filter(b, period)
                            )
                        }
                    )

    return pd.DataFrame(rows)


def gmm_comparisons(predictions):
    rows = []

    for ticker in STOCKS:
        for model in MODELS:
            for feature_set in [
                "V3 core",
                "M3 core + all macro"
            ]:
                pairs = [
                    ("base", "+ raw inputs"),
                    ("base", "+ regimes"),
                    ("+ raw inputs", "+ regimes")
                ]

                if feature_set == "V3 core":
                    pairs.append(
                        ("base", "+ regimes (2)")
                    )

                for version_a, version_b in pairs:
                    a = get_configuration(
                        predictions,
                        ticker,
                        model,
                        feature_set,
                        version_a
                    )

                    b = get_configuration(
                        predictions,
                        ticker,
                        model,
                        feature_set,
                        version_b
                    )

                    for period in PERIODS:
                        rows.append(
                            {
                                "ticker": ticker,
                                "model": model,
                                "feature_set": feature_set,
                                "version_a": version_a,
                                "version_b": version_b,
                                "period": period,
                                **paired_compare(
                                    period_filter(a, period),
                                    period_filter(b, period)
                                )
                            }
                        )

    return pd.DataFrame(rows)


def regime_performance(common):
    frames = []

    for model in MODELS:
        data = pd.read_csv(
            RESULTS / model / "by_regime.csv"
        )

        data["model"] = model

        frames.append(data)

    data = pd.concat(frames, ignore_index=True)

    return filter_common(data, common)


def ranking_analysis(predictions):
    daily_rows = []
    summary_rows = []

    for key, group in predictions.groupby(
        ["model", "feature_set", "version"]
    ):
        actual = group.pivot(
            index="date",
            columns="ticker",
            values="actual_return"
        ).reindex(columns=STOCKS)

        predicted = group.pivot(
            index="date",
            columns="ticker",
            values="predicted_return"
        ).reindex(columns=STOCKS)

        assert actual.notna().all().all()
        assert predicted.notna().all().all()
        assert actual.index.equals(predicted.index)

        actual_rank = actual.rank(axis=1)
        predicted_rank = predicted.rank(axis=1)

        correlations = actual_rank.corrwith(
            predicted_rank,
            axis=1
        )

        daily = pd.DataFrame(
            {
                "date": correlations.index,
                "spearman": correlations.to_numpy()
            }
        )

        daily["model"] = key[0]
        daily["feature_set"] = key[1]
        daily["version"] = key[2]

        daily_rows.append(daily)

        for period in PERIODS:
            part = period_filter(daily, period)

            if part.empty:
                continue

            values = part["spearman"].dropna().to_numpy()

            if len(values) >= 40:
                _, (lo, hi) = block_bootstrap_mean(values)
            else:
                lo, hi = np.nan, np.nan

            summary_rows.append(
                {
                    "model": key[0],
                    "feature_set": key[1],
                    "version": key[2],
                    "period": period,
                    "total_days": len(part),
                    "valid_days": len(values),
                    "undefined_days": len(part) - len(values),
                    "mean_spearman": (
                        values.mean()
                        if len(values)
                        else np.nan
                    ),
                    "spearman_lo": lo,
                    "spearman_hi": hi
                }
            )

    return (
        pd.concat(daily_rows, ignore_index=True),
        pd.DataFrame(summary_rows)
    )


def main():
    all_predictions = load_predictions()

    common = common_configurations(all_predictions)

    predictions = filter_common(
        all_predictions,
        common
    )

    validate_alignment(predictions)

    print(f"Common configurations: {len(common)}")
    print(f"Comparable predictions: {len(predictions):,}")

    scores = build_scores(predictions)

    cutoff = pd.Timestamp("2020-01-01")

    boundary_mask = (
        (predictions["date"] < cutoff)
        & (predictions["target_date"] >= cutoff)
    )

    selection_predictions = predictions.loc[
        ~boundary_mask
    ].copy()

    development_predictions = selection_predictions[
        selection_predictions["date"].dt.year.between(2015, 2019)
    ].copy()

    assert (
        development_predictions["target_date"] < cutoff
    ).all()

    development_counts = development_predictions.groupby(
        GROUP
    ).size()

    assert development_counts.eq(1257).all()

    print(
        f"Boundary predictions excluded from selection: "
        f"{int(boundary_mask.sum()):,}"
    )

    print("Development selection days per configuration: 1257")

    development_scores = build_scores(selection_predictions)

    selected = select_configurations(development_scores)

    assert len(selected) == len(STOCKS) * len(MODELS)
    assert selected["days"].eq(1257).all()

    selected_scores = selected_results(
        scores,
        selected
    )

    comparisons = model_comparisons(
        predictions,
        common
    )

    selected_comparisons = selected_model_comparisons(
        predictions,
        selected
    )

    macro = feature_comparisons(
        predictions,
        [
            ("V3 core", "M1 core + market macro"),
            ("V3 core", "M2 core + rates and economy"),
            ("V3 core", "M3 core + all macro")
        ]
    )

    sec = feature_comparisons(
        predictions,
        [
            ("V3 core", "S1 core + SEC"),
            (
                "M3 core + all macro",
                "S2 core + all macro + SEC"
            )
        ]
    )

    gmm = gmm_comparisons(predictions)

    regimes = regime_performance(common)

    selected_regimes = regimes.merge(
        selected[GROUP],
        on=GROUP,
        validate="many_to_one"
    )

    ranking_daily, ranking = ranking_analysis(
        predictions
    )

    _, development_ranking = ranking_analysis(
        development_predictions
    )

    ranking_selected = development_ranking[
        development_ranking["period"] == DEV
    ].sort_values(
        [
            "model",
            "mean_spearman",
            "feature_set",
            "version"
        ],
        ascending=[True, False, True, True]
    ).groupby(
        "model",
        as_index=False
    ).head(1)

    assert len(ranking_selected) == len(MODELS)
    assert ranking_selected["total_days"].eq(1257).all()

    ranking_selected_results = ranking.merge(
        ranking_selected[
            ["model", "feature_set", "version"]
        ],
        on=["model", "feature_set", "version"],
        validate="many_to_one"
    )

    outputs = {
        "all_model_scores": scores,
        "selected_configurations": selected,
        "selected_model_results": selected_scores,
        "model_comparisons": comparisons,
        "selected_model_comparisons": selected_comparisons,
        "macro_comparison": macro,
        "gmm_comparison": gmm,
        "sec_comparison": sec,
        "regime_performance": regimes,
        "selected_regime_performance": selected_regimes,
        "cross_stock_ranking_daily": ranking_daily,
        "cross_stock_ranking": ranking,
        "selected_ranking_configurations": ranking_selected,
        "selected_ranking_results": ranking_selected_results
    }

    assert len(outputs) == 14

    for name, data in outputs.items():
        data.to_csv(
            OUT / f"{name}.csv",
            index=False
        )

        print(f"{name}.csv: {len(data):,} rows")

    print("\nSelected configurations: 2015-2019")

    print(
        selected[
            GROUP + ["accuracy", "always_up", "edge_pts"]
        ].round(4).to_string(index=False)
    )

    print("\nSelected configurations: 2020-2026")

    print(
        selected_scores[
            selected_scores["period"] == CHECK
        ][
            GROUP
            + [
                "accuracy",
                "always_up",
                "edge_pts",
                "edge_lo_pts",
                "edge_hi_pts",
                "mae",
                "rmse"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nSelected cross-stock ranking results: 2020-2026")

    print(
        ranking_selected_results[
            ranking_selected_results["period"] == CHECK
        ].round(4).to_string(index=False)
    )

    print("\nFinal model analysis completed successfully.")
    print(f"Output directory: {OUT}")


if __name__ == "__main__":
    main()