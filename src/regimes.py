"""Market regimes from a Gaussian Mixture Model, refit once per test year.

Inputs (one row per S&P 500 trading day, all known by that day's close):
    gmm_log_vix           log of the previous day's VIX close (Yahoo). The VIX settles at
                          4:15pm ET, after the stock close, so the same-day close isn't known yet.
    gmm_log_sp500_vol21   log of S&P 500 21-day realized volatility (annualized)
    gmm_sp500_ret63       S&P 500 63-day return
    gmm_yield10_chg63     63-day change in the 10-year yield (point-in-time FRED, as of the day before)
The yield curve slope is left out: it drifts slowly with the rate cycle, so the GMM used it
as a calendar (with it in, one of three regimes was just 2005-2007). It stays a predictor.

For each fit year Y (2014-2026):
    - standardize and fit on every day from late 2005 through December 31 of Y-1
    - sort the components by mean VIX, so regime 0 is always the calmest
    - write regime probabilities for every day through the end of Y
No fit ever sees its own year. Models for test year Y (2015-2026) use two fits:
    - fit_year == Y-1 while picking settings, which is done by holding out year Y-1
      (see shared.tuning_split), so the held-out days are new to the GMM too
    - fit_year == Y for the final model and the test-year predictions
The 2014 fit is only there for that first step in 2015.

Main version: 3 regimes (calm, elevated, crisis). Check: 2 regimes (calm, stressed).
Both were fixed before any results; see project notes.

Outputs:
    data/processed/regimes/gmm_inputs.csv           the four inputs per date
    data/processed/regimes/regimes_k3.csv           fit_year, date, p_calm, p_elevated, p_crisis, regime
    data/processed/regimes/regimes_k2.csv           fit_year, date, p_calm, p_stressed, regime
    results/regimes/k_check.csv                     number-of-regimes check on 2005-2014 and 2005-2019
    results/regimes/fit_summary.csv                 each fit's regime sizes and average inputs

Run from the repo root: python src/regimes.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from build_modeling_table import previous_vix_close

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FRED_FINAL = ROOT / "data" / "processed" / "fred_final" / "fred_final.csv"
OUT = ROOT / "data" / "processed" / "regimes"
RESULTS = ROOT / "results" / "regimes"

INPUTS = ["gmm_log_vix", "gmm_log_sp500_vol21", "gmm_sp500_ret63", "gmm_yield10_chg63"]
FIT_YEARS = range(2014, 2027)   # 2014 is only used to pick settings for 2015
NAMES = {3: ["calm", "elevated", "crisis"], 2: ["calm", "stressed"]}


def regime_names(k):
    """Names for the main version and the check; other cluster counts (sensitivity check only)
    are numbered from calmest to highest VIX: c1, c2, ..."""
    return NAMES.get(k, [f"c{i + 1}" for i in range(k)])
N_INIT = 10          # restarts per fit; the best one is kept
SEED = 0


def build_inputs():
    """The four GMM inputs on the S&P 500 calendar, from 2005."""
    spx = pd.read_csv(RAW / "prices" / "GSPC.csv", parse_dates=["date"]).set_index("date")["adj_close"]
    vix = pd.read_csv(RAW / "prices" / "VIX.csv", parse_dates=["date"])
    fred = pd.read_csv(FRED_FINAL, parse_dates=["date"]).set_index("date")
    spx = spx[(spx.index >= "2004-01-01") & (spx.index <= fred.index.max())]

    log_ret = np.log(spx).diff()
    dgs10 = fred["DGS10"].reindex(spx.index)          # point in time: as of the day before
    x = pd.DataFrame({
        "gmm_log_vix": np.log(previous_vix_close(spx.index, vix)),
        "gmm_log_sp500_vol21": np.log(log_ret.rolling(21).std() * np.sqrt(252)),
        "gmm_sp500_ret63": spx / spx.shift(63) - 1,
        "gmm_yield10_chg63": dgs10 - dgs10.shift(63),
    }, index=spx.index)
    x.index.name = "date"
    return x.dropna()


def fit(z, k, seed=SEED, n_init=N_INIT):
    return GaussianMixture(k, covariance_type="full", n_init=n_init, random_state=seed, max_iter=500).fit(z)


def vix_order(gm):
    """Component indices sorted from lowest to highest mean (standardized) log VIX."""
    return np.argsort(gm.means_[:, 0])


def agreement(a, b, k):
    """Share of days with the same regime after the best one-to-one matching of labels."""
    m = np.array([[np.sum((a == i) & (b == j)) for j in range(k)] for i in range(k)])
    rows, cols = linear_sum_assignment(-m)
    return m[rows, cols].sum() / len(a)


def k_check(x):
    """Silhouette and stability for 2-4 regimes, on data through 2014 and through 2019."""
    rows = []
    for end in ["2014-12-31", "2019-12-31"]:
        train = x[x.index <= end]
        z = StandardScaler().fit_transform(train)
        for k in (2, 3, 4):
            labels = [fit(z, k, seed).predict(z) for seed in range(10)]
            agree = [agreement(labels[0], other, k) for other in labels[1:]]
            sizes = np.bincount(labels[0], minlength=k) / len(z)
            rows.append({"data_through": end[:4], "regimes": k, "days": len(z),
                         "silhouette": silhouette_score(z, labels[0]),
                         "min_agreement_across_seeds": min(agree),
                         "smallest_regime_share": sizes.min()})
    return pd.DataFrame(rows)


def yearly_regimes(x, k):
    """Refit once per test year on earlier days only; probabilities through the end of that year."""
    names = regime_names(k)
    tables, summary = [], []
    for year in FIT_YEARS:
        train = x[x.index < f"{year}-01-01"]
        scaler = StandardScaler().fit(train)
        gm = fit(scaler.transform(train), k)
        order = vix_order(gm)

        through_year = x[x.index <= f"{year}-12-31"]
        probs = gm.predict_proba(scaler.transform(through_year))[:, order]
        table = pd.DataFrame(probs, columns=[f"p_{n}" for n in names], index=through_year.index)
        table["regime"] = np.array(names)[probs.argmax(axis=1)]
        table.insert(0, "fit_year", year)
        tables.append(table.reset_index())

        train_labels = np.argmax(gm.predict_proba(scaler.transform(train))[:, order], axis=1)
        for j, name in enumerate(names):
            days = train[train_labels == j]
            summary.append({
                "regimes": k, "fit_year": year, "trained_through": f"{year - 1}-12-31", "regime": name,
                "share_of_training_days": len(days) / len(train),
                "avg_vix": np.exp(days["gmm_log_vix"]).mean(),
                "avg_sp500_vol21_pct": 100 * np.exp(days["gmm_log_sp500_vol21"]).mean(),
                "avg_sp500_ret63_pct": 100 * days["gmm_sp500_ret63"].mean(),
                "avg_yield10_chg63": days["gmm_yield10_chg63"].mean(),
            })
    return pd.concat(tables, ignore_index=True), pd.DataFrame(summary)


def check_tables(table, x, k):
    """No fit sees its own year, every date through each fit year is covered, probabilities sum to 1."""
    p_cols = [f"p_{n}" for n in regime_names(k)]
    assert np.allclose(table[p_cols].sum(axis=1), 1.0)
    assert not table.duplicated(["fit_year", "date"]).any()
    for year, part in table.groupby("fit_year"):
        assert part["date"].max() <= pd.Timestamp(f"{year}-12-31")
        expected = x.index[x.index <= f"{year}-12-31"]
        assert len(part) == len(expected), f"fit {year}: dates missing"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    x = build_inputs()
    x.reset_index().to_csv(OUT / "gmm_inputs.csv", index=False)
    print(f"GMM inputs: {len(x)} days, {x.index.min().date()} to {x.index.max().date()}")

    check = k_check(x)
    check.to_csv(RESULTS / "k_check.csv", index=False)
    print("\nNumber-of-regimes check (development data only):")
    print(check.round(3).to_string(index=False))

    summaries = []
    for k in (3, 2):
        table, summary = yearly_regimes(x, k)
        check_tables(table, x, k)
        table.to_csv(OUT / f"regimes_k{k}.csv", index=False)
        summaries.append(summary)
        print(f"\n{k} regimes: {table['fit_year'].nunique()} fits, {len(table)} rows -> regimes_k{k}.csv")
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(RESULTS / "fit_summary.csv", index=False)
    first = summary[summary["fit_year"] == 2015]
    print("\nFirst fit (trained through 2014):")
    print(first.drop(columns=["trained_through"]).round(2).to_string(index=False))
