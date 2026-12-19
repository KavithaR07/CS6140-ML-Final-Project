"""The stock screen behind the choice of Berkshire, PepsiCo and Tesla, on development data only.

Twelve candidates, June 29, 2010 (Tesla's first trading day) to December 31, 2019. For each stock:
    market_share     share of daily return variance explained by the S&P 500 (R squared)
    own_move_vol     size of its own moves: the residual of a regression on the S&P 500, annualized
    big_days_per_yr  days per year with a move bigger than 5% either way
    earn_share_big   share of its big own moves (residual above 3 standard deviations) that land on an
                     earnings day: the first trading day on or after an earnings filing (8-K item 2.02,
                     10-Q or 10-K), plus the next trading day
    earn_lift        earn_share_big divided by the share of all days that are earnings days

Run src/download_screen_data.py first. Writes:
    results/eda/stock_screen.csv
    results/figures/eda/stock_screen.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "screen"
OUT_CSV = ROOT / "results" / "eda" / "stock_screen.csv"
OUT_FIG = ROOT / "results" / "figures" / "eda" / "stock_screen.png"
START, END = "2010-06-29", "2019-12-31"

NAMES = {"BRK-B": "Berkshire", "KO": "Coca-Cola", "PEP": "PepsiCo", "PG": "P&G", "DUK": "Duke Energy",
         "WM": "Waste Mgmt", "MSFT": "Microsoft", "UNP": "Union Pacific", "AMZN": "Amazon", "NVDA": "Nvidia",
         "AMD": "AMD", "TSLA": "Tesla"}
CHOSEN = {"BRK-B": "#2a78d6", "PEP": "#eb6834", "TSLA": "#1baf7a"}
GRAY, INK, INK2, GRID = "#a9a8a0", "#0b0b0b", "#52514e", "#e1e0d9"


def returns(name):
    px = pd.read_csv(RAW / "prices" / f"{name}.csv", parse_dates=["date"]).set_index("date").adj_close
    return px.pct_change()


def screen():
    market = returns("GSPC")
    rows = []
    for ticker in NAMES:
        r = returns(ticker)
        both = pd.concat([r.rename("r"), market.rename("m")], axis=1).loc[START:END].dropna()
        a, m = both.r.to_numpy(), both.m.to_numpy()
        beta = np.cov(a, m)[0, 1] / np.var(m, ddof=1)
        own = a - beta * m
        years = len(a) / 252
        big = np.abs(own) > 3 * own.std()

        days = both.index
        filed = pd.read_csv(RAW / "earnings_filings" / f"{ticker}.csv", parse_dates=["filing_date"]).filing_date
        window = set()
        for f in filed:
            k = days.searchsorted(f)  # first trading day on or after the filing date
            window.update(j for j in (k, k + 1) if j < len(days))
        on_earn = np.zeros(len(days), bool)
        on_earn[sorted(window)] = True

        rows.append({"ticker": ticker, "name": NAMES[ticker], "days": len(a), "beta": beta,
                     "market_share": 1 - own.var() / a.var(),
                     "own_move_vol": own.std() * np.sqrt(252),
                     "big_days_per_yr": np.mean(np.abs(a) > 0.05) * 252,
                     "big_own_moves_per_yr": big.sum() / years,
                     "earn_share_big": on_earn[big].mean(),
                     "earn_share_all": on_earn.mean(),
                     "earn_lift": on_earn[big].mean() / on_earn.mean()})
    return pd.DataFrame(rows)


def chart(s):
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c3c2b7", "xtick.color": INK2, "ytick.color": INK2})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})

    # Label offsets in points, moved by hand where the staples and Microsoft/Union Pacific crowd together
    offsets = {"PEP": (2, -15, "center"), "KO": (6, 5, "left"), "PG": (0, 7, "center"),
               "MSFT": (4, -14, "left"), "UNP": (6, 5, "left")}
    for _, row in s.iterrows():
        color = CHOSEN.get(row.ticker, GRAY)
        chosen = row.ticker in CHOSEN
        left.scatter(row.market_share * 100, row.own_move_vol * 100, s=70 if chosen else 40, color=color,
                     zorder=3, edgecolor="white", linewidth=0.8)
        dx, dy, ha = offsets.get(row.ticker, (6, 3, "left"))
        left.annotate(row["name"], (row.market_share * 100, row.own_move_vol * 100), xytext=(dx, dy),
                      textcoords="offset points", ha=ha, fontsize=9.5 if chosen else 8.5,
                      color=color if chosen else INK2, fontweight="bold" if chosen else "normal")
    left.set_ylim(5, 56)
    left.set_xlabel("Share of daily moves explained by the S&P 500 (%)")
    left.set_ylabel("Size of its own moves (% per year)")
    left.set_title("How much the market drives each stock", loc="left", fontsize=11, color=INK)
    left.grid(color=GRID, lw=0.6)
    left.set_axisbelow(True)

    order = s.sort_values("earn_lift")
    colors = [CHOSEN.get(t, GRAY) for t in order.ticker]
    right.barh(order["name"], order.earn_lift, color=colors, height=0.65)
    for y, (lift, share) in enumerate(zip(order.earn_lift, order.earn_share_big)):
        right.text(lift + 0.15, y, f"{lift:.1f}×  ({share:.0%})", va="center", fontsize=8.5, color=INK2)
    right.axvline(1, color=INK2, lw=0.8, ls="--")
    right.set_xlim(0, order.earn_lift.max() * 1.35)
    right.set_xlabel("Big own moves on earnings days, × what chance would give")
    right.set_title("How much each stock moves on its own reports", loc="left", fontsize=11, color=INK)
    right.tick_params(axis="y", length=0)

    fig.suptitle("Stock screen: twelve candidates, June 2010 to December 2019", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.905, "Colored: the three stocks we chose. Own moves are what is left after removing the part "
             "that follows the S&P 500; a big own move is more than 3 standard deviations.",
             fontsize=9, color=INK2)
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.06, right=0.98, wspace=0.42)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    s = screen()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT_CSV, index=False)
    chart(s)
    show = s[["name", "market_share", "own_move_vol", "big_days_per_yr", "earn_share_big", "earn_lift"]].copy()
    print(show.round(3).to_string(index=False))
    print("Saved", OUT_CSV.relative_to(ROOT), "and", OUT_FIG.relative_to(ROOT))
