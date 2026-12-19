"""Download the data for the stock screen (src/eda_stock_screen.py).

Twelve candidate stocks were screened when choosing the three studied in the project. This
saves, for each candidate and for the S&P 500:

    data/raw/screen/prices/<TICKER>.csv          daily adjusted close, 2010 through 2019 (Yahoo Finance)
    data/raw/screen/earnings_filings/<TICKER>.csv earnings-type filings (SEC EDGAR submissions):
                                                  8-K item 2.02, 10-Q and 10-K, with filing date

Prices stop at 2019-12-31, so the screen can only see the development period. Unlike
src/download_data.py, only the fields the screen uses are kept, to keep the files small.

Run from the repo root:
    python src/download_screen_data.py

Uses the same Yahoo endpoint and SEC user agent as src/download_data.py.
"""
import csv
import json
import os
import time
from datetime import datetime, timedelta

from download_data import SEC_UA, YAHOO_UA, fetch

START, END = "2010-01-01", "2019-12-31"

# ticker: SEC CIK number (the twelve candidates of the original screen)
CANDIDATES = {"BRK-B": 1067983, "KO": 21344, "PEP": 77476, "PG": 80424, "DUK": 1326160, "WM": 823768,
              "MSFT": 789019, "UNP": 100885, "AMZN": 1018724, "NVDA": 1045810, "AMD": 2488, "TSLA": 1318605}

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw", "screen")


def download_prices(symbol, name):
    p1 = int(datetime(2009, 12, 1).timestamp())
    p2 = int(datetime(2020, 1, 2).timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={p1}&period2={p2}&interval=1d"
    result = json.loads(fetch(url, YAHOO_UA))["chart"]["result"][0]
    offset = result["meta"]["gmtoffset"]
    adj = result["indicators"]["adjclose"][0]["adjclose"]
    path = os.path.join(OUT, "prices", f"{name}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = 0
    with open(path, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["date", "adj_close"])
        for ts, a in zip(result["timestamp"], adj):
            day = (datetime(1970, 1, 1) + timedelta(seconds=ts + offset)).date().isoformat()
            if START <= day <= END and a is not None:
                out.writerow([day, a])
                rows += 1
    print(f"  prices/{name}.csv: {rows} days")


def download_filings(ticker, cik):
    base = "https://data.sec.gov"
    subs = json.loads(fetch(f"{base}/submissions/CIK{cik:010d}.json", SEC_UA))
    blocks = [subs["filings"]["recent"]]
    for page in subs["filings"].get("files", []):
        if page["filingTo"] >= START:
            time.sleep(0.2)
            blocks.append(json.loads(fetch(f"{base}/submissions/{page['name']}", SEC_UA)))
    rows = set()
    for b in blocks:
        items = b.get("items", [""] * len(b["form"]))
        for form, filed, item in zip(b["form"], b["filingDate"], items):
            if START <= filed <= END and (form in ("10-Q", "10-K") or (form == "8-K" and "2.02" in (item or ""))):
                rows.add((filed, form))
    path = os.path.join(OUT, "earnings_filings", f"{ticker}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["filing_date", "form"])
        out.writerows(sorted(rows))
    print(f"  earnings_filings/{ticker}.csv: {len(rows)} filings")


if __name__ == "__main__":
    print("Yahoo Finance prices")
    download_prices("%5EGSPC", "GSPC")
    for ticker in CANDIDATES:
        download_prices(ticker, ticker)
        time.sleep(0.3)
    print("SEC EDGAR filings")
    for ticker, cik in CANDIDATES.items():
        download_filings(ticker, cik)
        time.sleep(0.3)
