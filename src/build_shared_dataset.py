"""Build the frozen modeling dataset every model reads: data/processed/final/<TICKER>.csv

One row per trading day with:
    date, target_date      the day of the row, and the next trading day (when ret_next is realized)
    ret_next, up_next      next-day close-to-close return and its direction (the labels)
    every feature in feature_sets.ALL_FEATURES:
        stock features     src/features.py (pool)
        macro features     src/features.py (pool; point-in-time FRED + Yahoo VIX)
        SEC fundamentals   data/processed/fundamentals/<TICKER>_fundamentals.csv
        GMM inputs         data/processed/regimes/gmm_inputs.csv

A row is kept only if every feature exists and the label exists, so every feature set and
version is scored on exactly the same days for a given stock. Regime probabilities are not
in this file: they depend on the fit year, so they're joined per year with shared.add_regimes.

Run order from the repo root:
    python src/build_fred_point_in_time.py
    python src/build_modeling_table.py
    python src/sec_fundamental_features.py
    python src/regimes.py
    python src/build_shared_dataset.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from feature_sets import ALL_FEATURES, GMM_INPUTS, SEC
from features import MODEL_START, load_table, macro_features, stock_features

ROOT = Path(__file__).resolve().parent.parent
FUNDAMENTALS = ROOT / "data" / "processed" / "fundamentals"
GMM_INPUTS_FILE = ROOT / "data" / "processed" / "regimes" / "gmm_inputs.csv"
OUT = ROOT / "data" / "processed" / "final"
STOCKS = ["BRK-B", "PEP", "TSLA"]


def build(ticker, macro, gmm):
    table = load_table(ticker)
    labels = table[["date", "target_date", "ret_next", "up_next"]].copy()
    labels["target_date"] = pd.to_datetime(labels["target_date"])

    stock = stock_features(ticker)
    sec = pd.read_csv(FUNDAMENTALS / f"{ticker}_fundamentals.csv", parse_dates=["date"])[["date"] + SEC]

    data = (labels
            .merge(stock, on="date", how="left", validate="one_to_one")
            .merge(macro, on="date", how="left", validate="one_to_one")
            .merge(sec, on="date", how="left", validate="one_to_one")
            .merge(gmm, on="date", how="left", validate="one_to_one"))
    data = data.replace([np.inf, -np.inf], np.nan)

    keep = (data["date"] >= MODEL_START[ticker]) & data[ALL_FEATURES + ["ret_next"]].notna().all(axis=1)
    out = data.loc[keep, ["date", "target_date", "ret_next", "up_next"] + ALL_FEATURES].reset_index(drop=True)

    # Rows should be one unbroken run once they start; a gap would mean a feature went missing mid-history
    first = out["date"].min()
    expected = data[(data["date"] >= first) & data["ret_next"].notna()]
    if len(expected) != len(out):
        gaps = expected.loc[~expected["date"].isin(out["date"]), "date"]
        print(f"  note: {ticker} drops {len(gaps)} days after its first row, e.g. {list(gaps.dt.date[:3])}")
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    macro = macro_features()
    gmm = pd.read_csv(GMM_INPUTS_FILE, parse_dates=["date"])[["date"] + GMM_INPUTS]
    for ticker in STOCKS:
        out = build(ticker, macro, gmm)
        out.to_csv(OUT / f"{ticker}.csv", index=False)
        before_test = (out["date"] < "2015-01-01").sum()
        print(f"{ticker}: {len(out)} rows, {out['date'].min().date()} to {out['date'].max().date()} "
              f"({before_test} before 2015), {len(ALL_FEATURES)} features -> data/processed/final/{ticker}.csv")
