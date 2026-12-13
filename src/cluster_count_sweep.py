"""Sensitivity check: does the regime result depend on the number of clusters?

Not part of the main results. The main version (3 regimes) and the check (2) were fixed before
any results, and they stay that way. This refits the GMM with 2 to 10 clusters the same yearly,
no-leak way (regimes.yearly_regimes) and reruns each model on V3 core with each cluster count's
probabilities, to see whether any count changes the answer. Every count gets reported. None of
them is picked as a winner.

For each number of clusters k:
    stability   on data through 2014 only, before any test year: silhouette, agreement across
                10 restarts, smallest cluster's share of days
    versions    V3 core base, and V3 core + the k cluster probabilities (the calmest is left out
                because they add up to 1)
    tuning      shared.tuning_split with the GMM from the year before, then the final fit and the
                test predictions with that year's GMM (same as the main runs)
    scoring     shared.score_table (vs always-up) and shared.compare (vs base), block bootstrap

Models: Ridge for now. Random Forest and AdaBoost can be added to MODELS: each entry is a function
that takes the tuning rows (fit, check), the training and test rows and the feature list, and
returns the test-day predicted returns.

Outputs (results/sensitivity/cluster_count/):
    stability.csv     one row per k
    scores.csv        one row per model x stock x version x period
    comparisons.csv   each "+ k clusters" version minus base, per model, stock and period
    predictions.csv   every test-day prediction (not committed; this script recreates it)

Run from the repo root: python src/cluster_count_sweep.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_sets import FEATURE_SETS  # noqa: E402
from regimes import INPUTS, agreement, fit, regime_names, yearly_regimes  # noqa: E402
from ridge_baseline import clip_labels, make_model, pick_alpha  # noqa: E402
from shared import (PERIODS, PREDICTION_COLUMNS, ROOT, STOCKS, compare, load_dataset,  # noqa: E402
                    score_table, tuning_split, walk_forward)

OUT = ROOT / "results" / "sensitivity" / "cluster_count"
GMM_INPUTS_FILE = ROOT / "data" / "processed" / "regimes" / "gmm_inputs.csv"
CLUSTER_COUNTS = range(2, 11)
BASE_SET = "V3 core"
STABILITY_THROUGH = "2014-12-31"
SEEDS = 10


def ridge(fit_rows, check, train, test, features):
    alpha = pick_alpha(fit_rows, check, features)
    model = make_model(alpha).fit(train[features].to_numpy(), clip_labels(train["ret_next"]))
    return model.predict(test[features].to_numpy())


MODELS = {"ridge": ridge}


def stability(x, k):
    """Same measures as regimes.k_check, on data through 2014 only."""
    z = StandardScaler().fit_transform(x[x.index <= STABILITY_THROUGH])
    labels = [fit(z, k, seed).predict(z) for seed in range(SEEDS)]
    agree = [agreement(labels[0], other, k) for other in labels[1:]]
    return {"clusters": k, "data_through": STABILITY_THROUGH[:4], "days": len(z),
            "silhouette": silhouette_score(z, labels[0]),
            "min_agreement_across_restarts": min(agree),
            "smallest_cluster_share": np.bincount(labels[0], minlength=k).min() / len(z)}


def join(rows, table, fit_year, cols):
    part = table.loc[table["fit_year"] == fit_year, ["date"] + cols]
    out = rows.merge(part, on="date", how="left", validate="one_to_one")
    if out[cols].isna().any().any():
        raise RuntimeError(f"Missing cluster probabilities for fit year {fit_year}")
    return out


def run(model_name, predict, data, ticker, features, version, table=None, cols=()):
    cols = list(cols)
    rows = []
    for year, train, test in walk_forward(data):
        fit_rows, check = tuning_split(train, year)
        if table is not None:
            fit_rows, check = join(fit_rows, table, year - 1, cols), join(check, table, year - 1, cols)
            train, test = join(train, table, year, cols), join(test, table, year, cols)
        rows.append(pd.DataFrame({
            "ticker": ticker, "model": model_name, "feature_set": BASE_SET, "version": version,
            "date": test["date"].to_numpy(), "target_date": test["target_date"].to_numpy(),
            "actual_return": test["ret_next"].to_numpy(),
            "predicted_return": predict(fit_rows, check, train, test, features + cols),
            "train_mean": train["ret_next"].mean()}))
    return pd.concat(rows, ignore_index=True)


def compare_versions(preds):
    rows = []
    for (model, ticker), g in preds.groupby(["model", "ticker"]):
        base = g[g["version"] == "base"]
        for version in [v for v in g["version"].unique() if v != "base"]:
            other = g[g["version"] == version]
            for period, (first, last) in PERIODS.items():
                a = base[base["date"].dt.year.between(first, last)]
                b = other[other["date"].dt.year.between(first, last)]
                rows.append({"model": model, "ticker": ticker, "feature_set": BASE_SET, "version": version,
                             "clusters": int(version.split()[1]), "vs": "base", "period": period, **compare(a, b)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    x = pd.read_csv(GMM_INPUTS_FILE, parse_dates=["date"]).set_index("date")[INPUTS]
    features = FEATURE_SETS[BASE_SET][0]
    datasets = {t: load_dataset(t) for t in STOCKS}

    stab, tables = [], {}
    for k in CLUSTER_COUNTS:
        stab.append(stability(x, k))
        tables[k], _ = yearly_regimes(x, k)
        print(f"{k} clusters: fitted")
    stab = pd.DataFrame(stab)

    preds = []
    for model_name, predict in MODELS.items():
        for ticker, data in datasets.items():
            preds.append(run(model_name, predict, data, ticker, features, "base"))
            for k in CLUSTER_COUNTS:
                cols = [f"p_{n}" for n in regime_names(k)][1:]
                preds.append(run(model_name, predict, data, ticker, features, f"+ {k} clusters", tables[k], cols))
        print(f"{model_name}: done")
    preds = pd.concat(preds, ignore_index=True)[PREDICTION_COLUMNS]

    scores = score_table(preds)
    comparisons = compare_versions(preds)
    stab.to_csv(OUT / "stability.csv", index=False)
    scores.to_csv(OUT / "scores.csv", index=False)
    comparisons.to_csv(OUT / "comparisons.csv", index=False)
    preds.to_csv(OUT / "predictions.csv", index=False, float_format="%.8g")

    pd.set_option("display.width", 220)
    print("\nStability on data through 2014 (before any test year):")
    print(stab.round(3).to_string(index=False))
    s = scores.copy()
    s["clusters"] = s["version"].map(lambda v: 0 if v == "base" else int(v.split()[1]))
    for period in PERIODS:
        t = s[s["period"] == period].pivot_table(index="clusters", columns=["model", "ticker"], values="accuracy")
        up = s[s["period"] == period].groupby("ticker")["always_up"].first()
        print(f"\n{period}: share of days called right (0 = no clusters), always-up {dict((100 * up).round(1))}")
        print((100 * t).round(1).to_string())
    c = comparisons[(comparisons["diff_lo_pts"] > 0) | (comparisons["diff_hi_pts"] < 0)]
    print(f"\n+ k clusters vs base: {len(c)} of {len(comparisons)} intervals leave out 0")
    if len(c):
        print(c[["model", "ticker", "clusters", "period", "diff_pts", "diff_lo_pts", "diff_hi_pts"]].round(2).to_string(index=False))
