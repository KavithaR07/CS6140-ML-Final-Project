"""Build one modeling table per stock: one row per trading day.

Each row holds what was known at that day's close, plus the next-day labels.

    prices      the stock's own open/high/low/close/adj_close/volume, plus
                dividend-adjusted open/high/low, the S&P 500 close, and the VIX close
                from the day before (market quotes, never revised). The VIX keeps
                updating until 4:15pm ET, 15 minutes after stocks close, so the same-day
                VIX close isn't known at the 4pm close. The previous day's close is.
    macro       the point-in-time FRED file (data/processed/fred_final/fred_final.csv,
                built by src/build_fred_point_in_time.py from ALFRED vintages): for each
                trading day, only values that had been published by the day before
    labels      next trading day's return and direction (close to close),
                plus an open-to-close version as a side label

Not used: BAA10Y and DTWEXBGS (ALFRED archives start in 2014 and 2019), and FRED's
VIXCLS (replaced by the Yahoo VIX close, which matches ALFRED's first-published VIX on
99% of days and goes back before ALFRED's 2010 archive start).

Features (returns over 1/5/21/63 days, volatility, etc.) are built from this
table in the next step. Rows start in 2008 so those lookbacks have history.

Run from the repo root:
    python src/build_fred_point_in_time.py   (first, if FRED changed)
    python src/build_modeling_table.py
Output: data/processed/modeling/<TICKER>.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FRED_FINAL = ROOT / "data" / "processed" / "fred_final" / "fred_final.csv"
OUT = ROOT / "data" / "processed" / "modeling"

STOCKS = ["BRK-B", "PEP", "TSLA"]
TABLE_START = "2008-01-01"
END_DATE = "2026-10-30"  # last trading day in the raw data

# Columns taken from the point-in-time FRED file
FRED_COLUMNS = ["DGS10", "DGS2", "T10Y2Y", "DFII10", "T10YIE", "DCOILWTICO", "ICSA"]


def load_prices(name):
    df = pd.read_csv(RAW / "prices" / f"{name}.csv", parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_fred():
    fred = pd.read_csv(FRED_FINAL, parse_dates=["date"])
    if fred["date"].duplicated().any():
        raise RuntimeError("Duplicate dates in fred_final.csv")
    return fred[["date"] + FRED_COLUMNS]


def previous_vix_close(dates, vix):
    """VIX as known at each date's 4pm stock close: the last VIX close from an earlier day.

    The VIX keeps updating until 4:15pm ET, 15 minutes after stocks close, so the same-day
    close includes information from after the stock close. Holiday rows with no VIX value
    are skipped.
    """
    v = vix.loc[vix["close"].notna(), ["date", "close"]].sort_values("date")
    d = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates)).to_numpy(), "order": range(len(dates))})
    out = pd.merge_asof(d.sort_values("date"), v, on="date", allow_exact_matches=False)
    return out.sort_values("order")["close"].to_numpy()


def build(ticker, sp500, vix, fred):
    px = load_prices(ticker)
    px = px[(px["date"] >= TABLE_START) & (px["date"] <= END_DATE)].reset_index(drop=True)

    # open/high/low/close are split-adjusted only; adj_close also includes dividends.
    # Scale open/high/low the same way so they line up with adj_close.
    factor = px["adj_close"] / px["close"]
    for col in ["open", "high", "low"]:
        px[f"adj_{col}"] = px[col] * factor

    # S&P 500 close on the same day (4pm); VIX close from the day before (it settles at 4:15pm)
    px = px.merge(sp500[["date", "adj_close"]].rename(columns={"adj_close": "sp500_close"}),
                  on="date", how="left", validate="one_to_one")
    px["VIX"] = previous_vix_close(px["date"], vix)

    # FRED, point in time (fred_final is on the S&P 500 calendar, which covers every stock day)
    missing_days = ~px["date"].isin(fred["date"])
    if missing_days.any():
        raise RuntimeError(f"{ticker}: {missing_days.sum()} trading days not in fred_final.csv")
    px = px.merge(fred, on="date", how="left", validate="one_to_one")

    # Labels: what happens on the NEXT trading day
    next_close = px["adj_close"].shift(-1)
    px["ret_next"] = next_close / px["adj_close"] - 1            # close to close
    px["up_next"] = (px["ret_next"] > 0).astype("Int64")
    px.loc[px["ret_next"].isna(), "up_next"] = pd.NA               # last row has no next day
    px["ret_next_open_to_close"] = px["close"].shift(-1) / px["open"].shift(-1) - 1  # side label
    px["target_date"] = px["date"].shift(-1)                       # the day ret_next is realized

    px.insert(0, "ticker", ticker)
    return px


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sp500 = load_prices("GSPC")
    vix = load_prices("VIX")
    fred = load_fred()
    for ticker in STOCKS:
        table = build(ticker, sp500, vix, fred)
        table.to_csv(OUT / f"{ticker}.csv", index=False)
        print(f"{ticker}: {len(table)} rows, {table['date'].min().date()} to {table['date'].max().date()}, "
              f"{table.shape[1]} columns -> data/processed/modeling/{ticker}.csv")
