from pathlib import Path
import ast

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "final_analysis"
OUT = ROOT / "results" / "figures" / "final"

OUT.mkdir(parents=True, exist_ok=True)

PERIOD = "2020-2026 (check)"

STOCKS = ["BRK-B", "PEP", "TSLA"]

MODELS = ["ridge", "random_forest", "adaboost"]

LABELS = {
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost"
}

COLORS = {
    "ridge": "#4477AA",
    "random_forest": "#228833",
    "adaboost": "#EE7733"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def load(name):
    data = pd.read_csv(DATA / f"{name}.csv")
    return data[data["period"] == PERIOD].copy()


def save(fig, name):
    fig.tight_layout()

    fig.savefig(
        OUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Saved: {name}.png")


def accuracy_comparison():
    data = load("selected_model_results")

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(STOCKS))
    width = 0.19

    for i, model in enumerate(MODELS):
        part = data[
            data["model"] == model
        ].set_index("ticker").reindex(STOCKS)

        values = part["accuracy"].to_numpy() * 100

        bars = ax.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=LABELS[model],
            color=COLORS[model]
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=9
        )

    baseline = data.groupby(
        "ticker"
    )["always_up"].first().reindex(STOCKS) * 100

    bars = ax.bar(
        x + 1.5 * width,
        baseline,
        width,
        label="Always-up",
        color="#999999"
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=9
    )

    ax.set_xticks(x, STOCKS)
    ax.set_ylabel("Directional accuracy (%)")
    ax.set_ylim(0, 65)

    ax.set_title(
        "Directional Accuracy of Development-Selected Models\n"
        "Evaluation Period: 2020–2026"
    )

    ax.legend(ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save(fig, "01_model_accuracy")


def accuracy_confidence_intervals():
    data = load("selected_model_results")

    fig, ax = plt.subplots(figsize=(10, 7))

    labels = []
    position = 0

    for ticker in STOCKS:
        for model in MODELS:
            row = data[
                (data["ticker"] == ticker)
                & (data["model"] == model)
            ].iloc[0]

            edge = row["edge_pts"]
            lo = row["edge_lo_pts"]
            hi = row["edge_hi_pts"]

            ax.hlines(
                position,
                lo,
                hi,
                color=COLORS[model],
                linewidth=2
            )

            ax.scatter(
                edge,
                position,
                color=COLORS[model],
                s=65,
                zorder=3
            )

            labels.append(
                f"{ticker} — {LABELS[model]}"
            )

            position += 1

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        "Accuracy improvement over always-up (percentage points)"
    )

    ax.set_title(
        "Directional Accuracy Edge with 95% Confidence Intervals\n"
        "Paired Block Bootstrap, 2020–2026"
    )

    ax.grid(axis="x", alpha=0.2)

    save(fig, "02_accuracy_confidence_intervals")


def heatmap(data, columns, title, filename):
    row_keys = [
        (ticker, model)
        for ticker in STOCKS
        for model in MODELS
    ]

    matrix = np.full(
        (len(row_keys), len(columns)),
        np.nan
    )

    annotations = {}

    for i, (ticker, model) in enumerate(row_keys):
        for j, column in enumerate(columns):
            label, filters = column

            part = data[
                (data["ticker"] == ticker)
                & (data["model"] == model)
            ]

            for field, value in filters.items():
                part = part[part[field] == value]

            if len(part) != 1:
                raise ValueError(
                    f"Expected one row for {ticker}, "
                    f"{model}, {label}; found {len(part)}"
                )

            row = part.iloc[0]

            value = row["diff_pts"]

            significant = (
                row["diff_lo_pts"] > 0
                or row["diff_hi_pts"] < 0
            )

            matrix[i, j] = value

            annotations[i, j] = (
                f"{value:+.2f}"
                + ("*" if significant else "")
            )

    limit = max(
        2.0,
        np.nanmax(np.abs(matrix))
    )

    fig, ax = plt.subplots(
        figsize=(max(8, len(columns) * 2.5), 7)
    )

    image = ax.imshow(
        matrix,
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
        aspect="auto"
    )

    ax.set_xticks(
        range(len(columns)),
        [column[0] for column in columns]
    )

    ax.set_yticks(
        range(len(row_keys)),
        [
            f"{ticker} — {LABELS[model]}"
            for ticker, model in row_keys
        ]
    )

    for (i, j), label in annotations.items():
        ax.text(
            j,
            i,
            label,
            ha="center",
            va="center",
            color=(
                "white"
                if abs(matrix[i, j]) > limit * 0.65
                else "black"
            ),
            fontsize=11
        )

    for boundary in [2.5, 5.5]:
        ax.axhline(
            boundary,
            color="white",
            linewidth=3
        )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        shrink=0.8
    )

    colorbar.set_label(
        "Accuracy change (percentage points)"
    )

    ax.set_title(title, pad=15)

    fig.text(
        0.5,
        0.01,
        "* Individual 95% confidence interval excludes zero; "
        "not adjusted for multiple comparisons.",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])

    save(fig, filename)


def macro_contribution():
    data = load("macro_comparison")

    columns = [
        (
            "Market macro\n(M1)",
            {
                "new_feature_set":
                    "M1 core + market macro"
            }
        ),
        (
            "Rates and economy\n(M2)",
            {
                "new_feature_set":
                    "M2 core + rates and economy"
            }
        ),
        (
            "All macro\n(M3)",
            {
                "new_feature_set":
                    "M3 core + all macro"
            }
        )
    ]

    heatmap(
        data,
        columns,
        "Macroeconomic Feature Contribution\n"
        "Relative to V3 Core, 2020–2026",
        "03_macro_contribution"
    )


def gmm_contribution():
    data = load("gmm_comparison")

    columns = [
        (
            "V3 + GMM\n3 regimes",
            {
                "feature_set": "V3 core",
                "version_a": "base",
                "version_b": "+ regimes"
            }
        ),
        (
            "M3 + GMM\n3 regimes",
            {
                "feature_set": "M3 core + all macro",
                "version_a": "base",
                "version_b": "+ regimes"
            }
        ),
        (
            "V3 + GMM\n2 regimes",
            {
                "feature_set": "V3 core",
                "version_a": "base",
                "version_b": "+ regimes (2)"
            }
        )
    ]

    heatmap(
        data,
        columns,
        "GMM Regime Feature Contribution\n"
        "Relative to Corresponding Base Features, 2020–2026",
        "04_gmm_contribution"
    )


def gmm_vs_raw():
    data = load("gmm_comparison")

    columns = [
        (
            "V3: GMM vs raw",
            {
                "feature_set": "V3 core",
                "version_a": "+ raw inputs",
                "version_b": "+ regimes"
            }
        ),
        (
            "M3: GMM vs raw",
            {
                "feature_set": "M3 core + all macro",
                "version_a": "+ raw inputs",
                "version_b": "+ regimes"
            }
        )
    ]

    heatmap(
        data,
        columns,
        "GMM Probabilities versus Raw Market Inputs\n"
        "Directional Accuracy Difference, 2020–2026",
        "05_gmm_vs_raw"
    )


def sec_contribution():
    data = load("sec_comparison")

    columns = [
        (
            "Core + SEC\nV3 → S1",
            {
                "base_feature_set": "V3 core",
                "new_feature_set": "S1 core + SEC"
            }
        ),
        (
            "Macro + SEC\nM3 → S2",
            {
                "base_feature_set":
                    "M3 core + all macro",
                "new_feature_set":
                    "S2 core + all macro + SEC"
            }
        )
    ]

    heatmap(
        data,
        columns,
        "SEC Fundamental Feature Contribution\n"
        "Directional Accuracy Difference, 2020–2026",
        "06_sec_contribution"
    )


def regime_performance():
    data = load("selected_regime_performance")

    regimes = ["calm", "elevated", "crisis"]

    matrix = []
    labels = []

    for ticker in STOCKS:
        for model in MODELS:
            part = data[
                (data["ticker"] == ticker)
                & (data["model"] == model)
            ].set_index("regime").reindex(regimes)

            matrix.append(
                part["edge_pts"].to_numpy()
            )

            labels.append(
                f"{ticker} — {LABELS[model]}"
            )

    matrix = np.array(matrix)

    limit = max(
        5,
        np.nanmax(np.abs(matrix))
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(
        matrix,
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
        aspect="auto"
    )

    ax.set_xticks(
        range(3),
        [
            "Calm\n(n=859)",
            "Elevated\n(n=681)",
            "Crisis\n(n=176)"
        ]
    )

    ax.set_yticks(
        range(len(labels)),
        labels
    )

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:+.2f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if abs(matrix[i, j]) > limit * 0.65
                    else "black"
                )
            )

    for boundary in [2.5, 5.5]:
        ax.axhline(
            boundary,
            color="white",
            linewidth=3
        )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        shrink=0.8
    )

    colorbar.set_label(
        "Accuracy edge over always-up (percentage points)"
    )

    ax.set_title(
        "Model Performance across Market Regimes\n"
        "Development-Selected Configurations, 2020–2026"
    )

    save(fig, "07_regime_performance")


def ranking_performance():
    data = load("selected_ranking_results")

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, model in enumerate(MODELS):
        row = data[
            data["model"] == model
        ].iloc[0]

        mean = float(row["mean_spearman"])

        try:
            lo = float(row["spearman_lo"])
            hi = float(row["spearman_hi"])
        except (ValueError, TypeError):
            lo, hi = ast.literal_eval(
                str(row["spearman_hi"])
            )

            print(
                "Warning: legacy ranking CI format detected. "
                "Correct final_model_analysis.py before submission."
            )

        ax.hlines(
            i,
            lo,
            hi,
            color=COLORS[model],
            linewidth=2
        )

        ax.scatter(
            mean,
            i,
            color=COLORS[model],
            s=80,
            zorder=3
        )

        ax.annotate(
            f"{mean:.3f}",
            (mean, i),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center"
        )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    ax.set_yticks(
        range(len(MODELS)),
        [LABELS[model] for model in MODELS]
    )

    ax.invert_yaxis()
    ax.set_ylim(2.5, -0.5)

    ax.set_xlabel("Mean daily Spearman rank correlation")

    ax.set_title(
        "Exploratory Cross-Stock Ranking Performance\n"
        "95% Block Bootstrap Confidence Intervals, 2020–2026"
    )

    ax.grid(axis="x", alpha=0.2)

    save(fig, "08_cross_stock_ranking")


def main():
    accuracy_comparison()
    accuracy_confidence_intervals()
    macro_contribution()
    gmm_contribution()
    gmm_vs_raw()
    sec_contribution()
    regime_performance()
    ranking_performance()

    print("\nAll eight final visualizations generated.")
    print(f"Output directory: {OUT}")


if __name__ == "__main__":
    main()