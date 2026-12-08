"""Sanity checks on the shared datasets and regime tables, plus a tiny worked example.

Run from the repo root: python src/check_shared_pipeline.py

The example fits a plain Ridge (fixed penalty, no tuning) on the core set, base vs + regimes,
only to show how the pieces fit together. It scores the 2015-2019 compare period only.
It is NOT a result: the real model runs pick their settings properly.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from feature_sets import ALL_FEATURES, FEATURE_SETS, REGIME_COLUMNS, check_versions, regime_versions
from shared import (PREDICTION_COLUMNS, STOCKS, add_regimes, block_bootstrap_mean, compare, load_dataset,
                    load_regimes, score_table, walk_forward)

# ---- 1. datasets: one row per day, every feature present, labels line up
for ticker in STOCKS:
    d = load_dataset(ticker)
    assert not d["date"].duplicated().any()
    assert d[ALL_FEATURES + ["ret_next"]].notna().all().all()
    assert (d["target_date"] > d["date"]).all()
    assert ((d["ret_next"] > 0).astype(int) == d["up_next"]).all()
    print(f"{ticker}: {len(d)} rows, {d['date'].min().date()} to {d['date'].max().date()}, ok")

# ---- 2. walk-forward: no training label reaches into its test year
d = load_dataset("PEP")
for year, train, test in walk_forward(d):
    assert train["target_date"].max() < pd.Timestamp(f"{year}-01-01")
    assert test["date"].dt.year.eq(year).all()
print("walk-forward splits: ok")

# ---- 3. regimes: each fit only covers dates through its own year, and joins cleanly
for k in (3, 2):
    reg = load_regimes(k)
    for year, part in reg.groupby("fit_year"):
        assert part["date"].max() <= pd.Timestamp(f"{year}-12-31")
    for year, train, test in walk_forward(d):
        add_regimes(train, reg, year, k)
        add_regimes(test, reg, year, k)
print("regime tables: ok")

# ---- 4. bootstrap: random guesses shouldn't look like an edge
rng = np.random.default_rng(1)
noise = rng.integers(0, 2, 3000) - rng.integers(0, 2, 3000)
mean, (lo, hi) = block_bootstrap_mean(noise)
print(f"bootstrap on pure noise: mean {mean:+.3f}, 95% interval [{lo:+.3f}, {hi:+.3f}] (should include 0)")

# ---- 5. worked example: Ridge on the core set, base vs + regimes, compare period only
regimes = load_regimes(3)
rows = []
for ticker in STOCKS:
    data = load_dataset(ticker)
    for version, features in regime_versions("V3 core").items():
        if version == "+ raw inputs":
            continue
        for year, train, test in walk_forward(data):
            if year > 2019:
                break
            if version == "+ regimes":
                train, test = add_regimes(train, regimes, year), add_regimes(test, regimes, year)
            model = make_pipeline(StandardScaler(), Ridge(alpha=1e4)).fit(train[features], train["ret_next"])
            rows.append(pd.DataFrame({
                "ticker": ticker, "model": "ridge (example)", "feature_set": "V3 core", "version": version,
                "date": test["date"], "target_date": test["target_date"], "actual_return": test["ret_next"],
                "predicted_return": model.predict(test[features]), "train_mean": train["ret_next"].mean()}))
preds = pd.concat(rows, ignore_index=True)[PREDICTION_COLUMNS]
table = score_table(preds)
print("\nExample scores (2015-2019 only, not a result):")
print(table[table["period"] == "2015-2019 (compare)"][
    ["ticker", "version", "days", "accuracy", "always_up", "edge_pts", "edge_lo_pts", "edge_hi_pts"]].round(3).to_string(index=False))
for ticker in STOCKS:
    p = preds[preds["ticker"] == ticker]
    c = compare(p[p["version"] == "base"], p[p["version"] == "+ regimes"])
    print(f"{ticker}: + regimes vs base = {c['diff_pts']:+.2f} pts [{c['diff_lo_pts']:+.2f}, {c['diff_hi_pts']:+.2f}]")
print("\nAll checks passed.")
