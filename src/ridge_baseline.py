"""Ridge baseline on the shared pipeline: every frozen feature set plus the regime comparisons.

Setup
    data         shared.load_dataset: one row per trading day with every frozen feature, so all
                 feature sets and versions for a stock are scored on exactly the same days
    label        next trading day's return (close to close); its sign gives up/down
    walk-forward shared.walk_forward: expanding window, retrained once a year, test years 2015
                 through Oct 2026. Training rows are the ones whose label is known before Jan 1
                 of the test year (target_date < Jan 1).
    each fit     (all learned from that year's training rows only)
                 1. clip each feature to its 1st-99th percentile
                 2. standardize (Ridge's penalty treats every coefficient the same, so units matter)
                 3. clip extreme training labels at 3 standard deviations
                 4. pick the penalty strength (alpha) with shared.tuning_split: fit on rows whose
                    labels are known before Jan 1 of the year before the test year, score on that
                    year, then refit on the whole window. Regime versions use the GMM from the year
                    before for this step (it never saw the held-out year), and the test year's own
                    GMM for the final fit and the test predictions.
    runs         1. all 10 frozen feature sets (feature_sets.FEATURE_SETS), base version
                 2. regimes, 3 (main): on V3 core and M3, the base version plus
                      + raw inputs        the four GMM inputs as plain features
                      + regimes           regime probabilities
                      + regimes x moves   regime probabilities, plus each one times the overnight
                                          gap and times the days 2-5 return
                 3. regimes, 2 (check): on V3 core, + regimes (2) and + regimes (2) x moves
                 Plain regime columns only shift Ridge's prediction up or down. The "x moves"
                 versions let the effect of recent moves differ by regime, which trees can do on
                 their own, so only Ridge gets them.
    scoring      shared.score_table: accuracy vs always guessing "up", with block-bootstrap intervals
                 shared.compare: each regime version minus base on the same days, paired
    periods      2015-2019 is where versions get compared; 2020-2026 is the check

Outputs (results/ridge/)
    predictions.csv    every test-day prediction, columns shared.PREDICTION_COLUMNS
    scores.csv         one row per stock x feature set x version x period
    comparisons.csv    each regime version minus base, per stock and period
    fits.csv           one row per yearly fit: training rows, rows used to pick alpha, chosen alpha
    coefficients.csv   each yearly fit's coefficients (per standard deviation of the feature)

Run from the repo root: python src/ridge_baseline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_sets import (CHECK_BASE_SET, FEATURE_SETS, REGIME_BASE_SETS, REGIME_COLUMNS,  # noqa: E402
                          check_versions, regime_versions)
from shared import (PERIODS, PREDICTION_COLUMNS, STOCKS, add_regimes, compare, load_dataset,  # noqa: E402
                    load_regimes, score_table, tuning_split, walk_forward)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "ridge"
MODEL = "ridge"
ALPHAS = np.logspace(-2, 7, 19)  # up to 1e7: at the top every coefficient is about zero (= predict the average)
INTERACT_WITH = ["gap_overnight", "ret_days2to5"]

# Kept for older scripts that import it (random_forest.py); the sets live in feature_sets.py.
VARIATIONS = FEATURE_SETS


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Clip each column to percentiles learned on the training rows."""

    def __init__(self, lower=1, upper=99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        self.lo_ = np.nanpercentile(X, self.lower, axis=0)
        self.hi_ = np.nanpercentile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)


def make_model(alpha):
    return Pipeline([("clip", PercentileClipper()), ("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def clip_labels(y):
    s = y.std()
    return y.clip(y.mean() - 3 * s, y.mean() + 3 * s)


# ---------------------------------------------------------------- what gets run
def interaction_columns(k):
    return [f"{p}*{m}" for p in REGIME_COLUMNS[k] for m in INTERACT_WITH]


def add_interactions(rows, k):
    rows = rows.copy()
    for p in REGIME_COLUMNS[k]:
        for m in INTERACT_WITH:
            rows[f"{p}*{m}"] = rows[p] * rows[m]
    return rows


def run_list():
    """(feature_set, version, features, regime k or None, with interactions)"""
    runs = [(name, "base", feats, None, False) for name, (feats, _) in FEATURE_SETS.items()]
    for name in REGIME_BASE_SETS:
        v = regime_versions(name)
        runs += [(name, "+ raw inputs", v["+ raw inputs"], None, False),
                 (name, "+ regimes", v["+ regimes"], 3, False),
                 (name, "+ regimes x moves", v["+ regimes"] + interaction_columns(3), 3, True)]
    c = check_versions()["+ regimes (2)"]
    runs += [(CHECK_BASE_SET, "+ regimes (2)", c, 2, False),
             (CHECK_BASE_SET, "+ regimes (2) x moves", c + interaction_columns(2), 2, True)]
    return runs


# ---------------------------------------------------------------- fitting
def pick_alpha(fit, check, features):
    """The alpha with the lowest squared error on the held-out year (see shared.tuning_split)."""
    X_fit, y_fit = fit[features].to_numpy(), clip_labels(fit["ret_next"])
    X_check, y_check = check[features].to_numpy(), check["ret_next"].to_numpy()
    errors = [np.mean((make_model(a).fit(X_fit, y_fit).predict(X_check) - y_check) ** 2) for a in ALPHAS]
    return ALPHAS[int(np.argmin(errors))]


def run_one(data, regimes, feature_set, version, features, k, interact):
    preds, fits, coefs = [], [], []
    for year, train, test in walk_forward(data):
        fit, check = tuning_split(train, year)
        if k is not None:
            # picking alpha: the GMM from the year before, which never saw the held-out year
            fit, check = add_regimes(fit, regimes[k], year - 1, k), add_regimes(check, regimes[k], year - 1, k)
            # final model and test predictions: this year's GMM, as before
            train, test = add_regimes(train, regimes[k], year, k), add_regimes(test, regimes[k], year, k)
        if interact:
            fit, check = add_interactions(fit, k), add_interactions(check, k)
            train, test = add_interactions(train, k), add_interactions(test, k)
        assert train["date"].is_monotonic_increasing and train["target_date"].max() < test["date"].min()
        alpha = pick_alpha(fit, check, features)
        model = make_model(alpha).fit(train[features].to_numpy(), clip_labels(train["ret_next"]))
        preds.append(pd.DataFrame({
            "date": test["date"].to_numpy(), "target_date": test["target_date"].to_numpy(),
            "actual_return": test["ret_next"].to_numpy(), "predicted_return": model.predict(test[features].to_numpy()),
            "train_mean": train["ret_next"].mean()}))
        fits.append({"test_year": year, "train_rows": len(train), "train_start": train["date"].min().date(),
                     "train_end": train["date"].max().date(), "tuning_fit_rows": len(fit),
                     "tuning_check_rows": len(check), "alpha": alpha})
        coefs.append(pd.DataFrame({"test_year": year, "feature": features,
                                   "coef": model.named_steps["ridge"].coef_, "alpha": alpha}))
    label = {"model": MODEL, "feature_set": feature_set, "version": version}
    return (pd.concat(preds).assign(**label), pd.DataFrame(fits).assign(**label), pd.concat(coefs).assign(**label))


def compare_versions(preds):
    """Each non-base version minus base on the same feature set, per stock and period."""
    rows = []
    for (ticker, feature_set), group in preds.groupby(["ticker", "feature_set"]):
        base = group[group["version"] == "base"]
        for version in group["version"].unique():
            if version == "base":
                continue
            other = group[group["version"] == version]
            for period, (first, last) in PERIODS.items():
                a = base[base["date"].dt.year.between(first, last)]
                b = other[other["date"].dt.year.between(first, last)]
                rows.append({"ticker": ticker, "model": MODEL, "feature_set": feature_set,
                             "version": version, "vs": "base", "period": period, **compare(a, b)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    regimes = {3: load_regimes(3), 2: load_regimes(2)}
    runs = run_list()
    preds, fits, coefs = [], [], []
    for ticker in STOCKS:
        data = load_dataset(ticker)
        print(f"{ticker}: {len(data)} rows, {data['date'].min().date()} to {data['date'].max().date()}, "
              f"{len(runs)} runs")
        for feature_set, version, features, k, interact in runs:
            p, f, c = run_one(data, regimes, feature_set, version, features, k, interact)
            preds.append(p.assign(ticker=ticker))
            fits.append(f.assign(ticker=ticker))
            coefs.append(c.assign(ticker=ticker))

    preds = pd.concat(preds, ignore_index=True)[PREDICTION_COLUMNS]
    fits = pd.concat(fits, ignore_index=True)
    coefs = pd.concat(coefs, ignore_index=True)
    lead = ["ticker", "model", "feature_set", "version"]
    fits = fits[lead + [c for c in fits.columns if c not in lead]]
    coefs = coefs[lead + [c for c in coefs.columns if c not in lead]]

    scores = score_table(preds)
    alpha = fits.groupby(lead)["alpha"].median().rename("median_alpha").reset_index()
    scores = scores.merge(alpha, on=lead, how="left")
    comparisons = compare_versions(preds)

    preds.to_csv(OUT / "predictions.csv", index=False, float_format="%.8g")
    scores.to_csv(OUT / "scores.csv", index=False)
    comparisons.to_csv(OUT / "comparisons.csv", index=False)
    fits.to_csv(OUT / "fits.csv", index=False)
    coefs.to_csv(OUT / "coefficients.csv", index=False)

    pd.set_option("display.width", 250)
    period = "2015-2019 (compare)"
    show = scores[(scores["period"] == period) & (scores["version"] == "base")]
    print(f"\n{period}, every feature set (base version):")
    print(show[["ticker", "feature_set", "days", "accuracy", "always_up", "edge_pts", "edge_lo_pts", "edge_hi_pts",
                "pred_up_share", "median_alpha"]].round(3).to_string(index=False))
    show = comparisons[comparisons["period"] == period]
    print(f"\n{period}, regime versions minus base (points of accuracy, 95% block-bootstrap interval):")
    print(show[["ticker", "feature_set", "version", "accuracy_a", "accuracy_b", "diff_pts", "diff_lo_pts",
                "diff_hi_pts"]].round(3).to_string(index=False))
    print(f"\nWrote {OUT.relative_to(ROOT)}: predictions ({len(preds)} rows), scores, comparisons, fits, coefficients")
