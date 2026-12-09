"""Shared data loading, walk-forward splits and scoring for every model.

Every model (Ridge, Random Forest, AdaBoost) reads the same frozen datasets through these
functions, so they all see the same rows, features and splits, and get scored the same way.

    from shared import STOCKS, load_dataset, load_regimes, add_regimes, walk_forward, tuning_split, score_table
    from feature_sets import FEATURE_SETS, regime_versions, check_versions

    data = load_dataset("PEP")                     # one row per trading day, all frozen features
    regimes = load_regimes(3)                      # long table: fit_year, date, p_calm, p_elevated, p_crisis
    for year, train, test in walk_forward(data):
        fit, check = tuning_split(train, year)     # pick settings: fit on `fit`, score on `check` (year - 1)
        # regime versions only: the tuning step uses the GMM from the year before,
        # the final model and the test year use this year's GMM
        fit, check = add_regimes(fit, regimes, year - 1), add_regimes(check, regimes, year - 1)
        train, test = add_regimes(train, regimes, year), add_regimes(test, regimes, year)
        ...pick settings on fit/check, refit on train[features] with them, predict test[features]...

Predictions files should have the columns in PREDICTION_COLUMNS. score_table() turns them
into accuracy vs always-up with block-bootstrap intervals, per period.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from feature_sets import ALL_FEATURES, REGIME_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "data" / "processed" / "final"
REGIMES = ROOT / "data" / "processed" / "regimes"

STOCKS = ["BRK-B", "PEP", "TSLA"]
TEST_YEARS = range(2015, 2027)
PERIODS = {
    "2015-2019 (compare)": (2015, 2019),   # development: pick feature sets / settings here
    "2020-2026 (check)": (2020, 2026),     # evaluation: never tune on this
    "2015-2026": (2015, 2026),
}
PREDICTION_COLUMNS = ["ticker", "model", "feature_set", "version", "date", "target_date",
                      "actual_return", "predicted_return", "train_mean"]
BLOCK_DAYS = 20       # about a month of trading days
N_BOOT = 2000


# ---------------------------------------------------------------- data
def load_dataset(ticker):
    """Frozen modeling dataset: date, target_date, ret_next, up_next and every feature in ALL_FEATURES."""
    data = pd.read_csv(FINAL / f"{ticker}.csv", parse_dates=["date", "target_date"])
    missing = [f for f in ALL_FEATURES if f not in data.columns]
    if missing:
        raise RuntimeError(f"{ticker}: dataset is missing {missing}; rerun src/build_shared_dataset.py")
    return data


def load_regimes(k=3):
    """Regime probabilities from the yearly GMM fits (k=3 main, k=2 check)."""
    return pd.read_csv(REGIMES / f"regimes_k{k}.csv", parse_dates=["date"])


def add_regimes(rows, regimes, fit_year, k=3):
    """Attach the regime columns from the GMM fitted for fit_year (trained on days before that year)."""
    cols = REGIME_COLUMNS[k]
    part = regimes.loc[regimes["fit_year"] == fit_year, ["date"] + cols]
    out = rows.merge(part, on="date", how="left", validate="one_to_one")
    if out[cols].isna().any().any():
        raise RuntimeError(f"Missing regime probabilities for fit year {fit_year}")
    return out


def walk_forward(data):
    """Expanding window, retrained once a year.

    train: every row whose label is known before January 1 of the test year
           (target_date < Jan 1, so no training label reaches into the test year)
    test:  every row dated in the test year
    """
    for year in TEST_YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        train = data[data["target_date"] < start]
        test = data[data["date"].dt.year == year]
        if not test.empty:
            yield year, train, test


def tuning_split(train, year):
    """Hold out the year before the test year for picking settings (alpha, tree depth, ...).

    It's walk_forward one year back:
      fit:   training rows whose label is known before Jan 1 of year - 1
      check: training rows dated in year - 1
    For regime versions, join both with the GMM from the year before:
        add_regimes(fit, regimes, year - 1) and add_regimes(check, regimes, year - 1)
    That GMM was fit on days before year - 1, so the held-out days are new to it, the same way
    the test days are new to the test year's GMM. After picking settings, refit on the whole
    training window with add_regimes(train, regimes, year) and predict the test year, as before.
    """
    start = pd.Timestamp(f"{year - 1}-01-01")
    fit = train[train["target_date"] < start]
    check = train[train["date"].dt.year == year - 1]
    if fit.empty or check.empty:
        raise RuntimeError(f"No rows to pick settings with for test year {year}")
    return fit, check


# ---------------------------------------------------------------- scoring
def block_bootstrap_mean(daily, block=BLOCK_DAYS, n_boot=N_BOOT, seed=0):
    """Mean of a daily series and a 95% interval from a moving-block bootstrap.

    Resamples runs of `block` consecutive days instead of single days, so days that move
    together (volatile stretches, trends) stay together. That's what the plain
    1.96 * sqrt(p(1-p)/n) band ignored.
    """
    d = np.asarray(daily, dtype=float)
    n = len(d)
    if n < 2 * block:
        return d.mean(), (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return d.mean(), (lo, hi)


def score(pred, block=BLOCK_DAYS):
    """Accuracy vs always-up for one set of predictions (one stock, model, set, version, period).

    edge = model accuracy - always-up accuracy, in points, with a paired block-bootstrap
    95% interval. If the interval includes 0, the model isn't distinguishable from always-up.
    """
    p = pred.sort_values("date")
    actual_up = (p["actual_return"] > 0).to_numpy()
    model_right = ((p["predicted_return"] > 0).to_numpy() == actual_up).astype(float)
    edge, (lo, hi) = block_bootstrap_mean(model_right - actual_up, block)
    err_model = np.abs(p["predicted_return"] - p["actual_return"]).to_numpy()
    err_mean = np.abs(p["train_mean"] - p["actual_return"]).to_numpy()
    mae_diff, (mlo, mhi) = block_bootstrap_mean(err_model - err_mean, block)
    return {
        "days": len(p),
        "accuracy": model_right.mean(),
        "always_up": actual_up.mean(),
        "edge_pts": 100 * edge, "edge_lo_pts": 100 * lo, "edge_hi_pts": 100 * hi,
        "pred_up_share": (p["predicted_return"] > 0).mean(),
        "mae": err_model.mean(), "mae_train_mean": err_mean.mean(),
        "mae_diff": mae_diff, "mae_diff_lo": mlo, "mae_diff_hi": mhi,
    }


def compare(pred_a, pred_b, block=BLOCK_DAYS):
    """Paired comparison of two versions on the same days (e.g. '+ regimes' minus 'base').

    Positive diff_pts = version b is right more often. Interval from the block bootstrap.
    """
    keys = ["ticker", "date"]
    m = pred_a[keys + ["actual_return", "predicted_return"]].merge(
        pred_b[keys + ["predicted_return"]], on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    m = m.sort_values("date")
    up = m["actual_return"] > 0
    right_a = ((m["predicted_return_a"] > 0) == up).astype(float)
    right_b = ((m["predicted_return_b"] > 0) == up).astype(float)
    diff, (lo, hi) = block_bootstrap_mean(right_b - right_a, block)
    return {"days": len(m), "accuracy_a": right_a.mean(), "accuracy_b": right_b.mean(),
            "diff_pts": 100 * diff, "diff_lo_pts": 100 * lo, "diff_hi_pts": 100 * hi}


def score_table(preds, block=BLOCK_DAYS):
    """Score every (ticker, model, feature_set, version) in a predictions frame, per period."""
    missing = [c for c in PREDICTION_COLUMNS if c not in preds.columns]
    if missing:
        raise RuntimeError(f"Predictions are missing columns {missing}")
    rows = []
    group_cols = ["ticker", "model", "feature_set", "version"]
    for key, group in preds.groupby(group_cols):
        years = group["date"].dt.year
        for period, (first, last) in PERIODS.items():
            part = group[years.between(first, last)]
            if len(part):
                rows.append({**dict(zip(group_cols, key)), "period": period, **score(part, block)})
    return pd.DataFrame(rows)
