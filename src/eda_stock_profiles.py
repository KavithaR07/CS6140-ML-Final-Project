"""Development-period EDA behind report Tables 1, 3 and 4. Uses June 2010 to December 2019 only.

Writes to results/eda/:
    stock_profiles.csv        Table 1: volatility, correlation and beta with the S&P 500, share of daily
                              variance the market explains, report-day move vs a normal day
    autocorrelation.csv       Table 3: day-to-day autocorrelation of returns and of absolute returns,
                              and the share of up days
    quarterly_events.csv      one row per quarterly report: reported-number changes and the stock's moves
    fundamentals_vs_moves.csv Table 4: rank correlations between those changes and the moves, with
                              bootstrap intervals, per stock and pooled

How the quarterly check works:
    - Quarterly revenue and net income come from data/processed/sec_core_cleaned: 3-month values as first
      filed, and Q4 = full year minus the 9-month year-to-date total.
    - The release day is the first 4pm close at or after the earliest earnings-type filing (8-K item 2.02,
      10-Q or 10-K) from 10 days after the quarter ends to the day the 10-Q/10-K was filed. The 10-day gap
      skips Tesla's delivery announcements, which come out in the first days after a quarter.
    - Moves have the market's part removed with a beta from the previous 250 trading days.

Run from the repo root: python src/eda_stock_profiles.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import load_table, reaction_days, report_times  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "eda"
STOCKS = ["BRK-B", "PEP", "TSLA"]
START, END = pd.Timestamp("2010-06-29"), pd.Timestamp("2019-12-31")
rng = np.random.default_rng(0)


def stock_profiles():
    rows, auto = [], []
    for t in STOCKS:
        d = load_table(t)
        d["ret"], d["mkt"] = d.adj_close.pct_change(), d.sp500_close.pct_change()
        d["report_day"] = False
        d.loc[d.index[reaction_days(d.date, t)], "report_day"] = True
        dev = d[(d.date >= START) & (d.date <= END)].dropna(subset=["ret", "mkt"])
        rows.append({
            "ticker": t,
            "daily_volatility_pct": 100 * dev.ret.std(),
            "corr_with_sp500": dev.ret.corr(dev.mkt),
            "beta": np.cov(dev.ret, dev.mkt)[0, 1] / dev.mkt.var(),
            "market_share_of_variance": dev.ret.corr(dev.mkt) ** 2,
            "report_days": int(dev.report_day.sum()),
            "report_day_move_vs_normal": dev[dev.report_day].ret.abs().mean() / dev[~dev.report_day].ret.abs().mean(),
        })
        auto.append({"ticker": t, "return_autocorr_lag1": dev.ret.autocorr(1),
                     "abs_return_autocorr_lag1": dev.ret.abs().autocorr(1), "share_up_days": (dev.ret > 0).mean()})
    return pd.DataFrame(rows), pd.DataFrame(auto)


def quarterly(core, metric):
    c = core[core.metric == metric].copy()
    c["dur"] = (c.end - c.start).dt.days
    first = lambda x: x.sort_values("filed").groupby("end").first()  # noqa: E731
    q = first(c[c.dur.between(75, 100)])[["start", "filed", "value"]]
    fy = first(c[c.dur.between(350, 380)])
    ytd9 = c[c.dur.between(240, 290)].sort_values("filed")
    q4 = []
    for end, f in fy.iterrows():
        if end in q.index:
            continue
        m = ytd9[(ytd9.start == f.start) & (ytd9.end < end)]
        if len(m):
            m = m.sort_values(["end", "filed"]).iloc[-1]
            q4.append({"end": end, "start": m.end + pd.Timedelta(days=1), "filed": f.filed, "value": f.value - m.value})
    if q4:
        q = pd.concat([q, pd.DataFrame(q4).set_index("end")])
    return q.sort_index()


def lookup(series, when, lo, hi):
    hit = series[(series.index >= when - pd.Timedelta(days=hi)) & (series.index <= when - pd.Timedelta(days=lo))]
    return hit.iloc[-1] if len(hit) else np.nan


def events(ticker):
    px = load_table(ticker)
    px["ret"] = px.adj_close.pct_change()
    px["mkt"] = px.sp500_close.pct_change()
    px["beta"] = (px.ret.rolling(250).cov(px.mkt) / px.mkt.rolling(250).var()).shift(1)
    px["abn"] = px.ret - px.beta * px.mkt

    core = pd.read_csv(ROOT / f"data/processed/sec_core_cleaned/{ticker}_sec_core_cleaned.csv",
                       parse_dates=["start", "end", "filed"])
    core = core[core.form.isin(["10-Q", "10-K"])]
    rev, ni = quarterly(core, "revenue"), quarterly(core, "net_income")
    q = rev.rename(columns={"value": "revenue"}).join(ni[["value"]].rename(columns={"value": "net_income"}), how="inner")
    q["margin"] = q.net_income / q.revenue
    q["growth"] = [r / lookup(q.revenue, e, 350, 380) - 1 for e, r in q.revenue.items()]
    q["growth_change"] = [g - lookup(q.growth, e, 75, 130) for e, g in q.growth.items()]
    q["margin_change_yoy"] = [m - lookup(q.margin, e, 350, 380) for e, m in q.margin.items()]

    times = pd.Series(report_times(ticker))
    closes = px.date + pd.Timedelta(hours=16)
    rows = []
    for end, f in q.iterrows():
        window = times[(times > end + pd.Timedelta(days=10)) & (times < f.filed + pd.Timedelta(days=1))]
        release = window.min() if len(window) else f.filed + pd.Timedelta(hours=16)
        i = int(closes.searchsorted(release))
        if i + 1 >= len(px):
            continue
        qe = px.index[px.date <= end].max()
        qs = px.index[px.date <= end - pd.Timedelta(days=91)].max()
        if pd.isna(qs) or pd.isna(qe):
            continue
        r_q = px.adj_close[qe] / px.adj_close[qs] - 1
        m_q = px.sp500_close[qe] / px.sp500_close[qs] - 1
        rows.append({
            "ticker": ticker, "quarter_end": end, "filed": f.filed, "release": release,
            "reaction_day": px.date[i], "days_after_quarter": (px.date[i] - end).days,
            "move_day0": px.abn[i], "move_day0_1": px.abn[i] + px.abn[i + 1],
            "quarter_move": r_q - px.beta[qe] * m_q,
            "revenue_growth": f.growth, "growth_change": f.growth_change, "margin_change_yoy": f.margin_change_yoy,
        })
    ev = pd.DataFrame(rows)
    return ev[(ev.reaction_day >= START) & (ev.reaction_day <= END)]


def boot_spearman(x, y, n=2000):
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(d) < 10:
        return len(d), np.nan, np.nan, np.nan
    rho = np.corrcoef(d.x.rank(), d.y.rank())[0, 1]
    idx = rng.integers(0, len(d), size=(n, len(d)))
    sims = [pd.Series(d.x.to_numpy()[i]).corr(pd.Series(d.y.to_numpy()[i]), method="spearman") for i in idx]
    lo, hi = np.nanpercentile(sims, [2.5, 97.5])
    return len(d), rho, lo, hi


TESTS = [
    ("release-day move", "move_day0", "revenue growth", "revenue_growth"),
    ("release-day move", "move_day0", "change in revenue growth", "growth_change"),
    ("release-day move", "move_day0", "margin change vs a year ago", "margin_change_yoy"),
    ("release day + next day", "move_day0_1", "change in revenue growth", "growth_change"),
    ("release day + next day", "move_day0_1", "margin change vs a year ago", "margin_change_yoy"),
    ("size of release-day move", "move_size", "size of change in revenue growth", "growth_change_size"),
    ("quarter's own move", "quarter_move", "revenue growth", "revenue_growth"),
    ("quarter's own move", "quarter_move", "margin change vs a year ago", "margin_change_yoy"),
]


def fundamentals_vs_moves():
    ev = pd.concat([events(t) for t in STOCKS], ignore_index=True)
    ev["move_size"] = ev.move_day0.abs()
    ev["growth_change_size"] = ev.growth_change.abs()
    pooled = ev.copy()
    for col in {t[1] for t in TESTS} | {t[3] for t in TESTS}:
        pooled[col] = pooled.groupby("ticker")[col].rank(pct=True)
    out = []
    for name, g in list(ev.groupby("ticker")) + [("all three (ranked within stock)", pooled)]:
        for move_name, move, num_name, num in TESTS:
            n, rho, lo, hi = boot_spearman(g[num], g[move])
            out.append({"stock": name, "stock move (market removed)": move_name, "reported number": num_name,
                        "quarters": n, "rank_corr": rho, "lo_95": lo, "hi_95": hi, "beyond_noise": (lo > 0) or (hi < 0)})
    return ev, pd.DataFrame(out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    profiles, auto = stock_profiles()
    profiles.to_csv(OUT / "stock_profiles.csv", index=False)
    auto.to_csv(OUT / "autocorrelation.csv", index=False)
    print(profiles.round(3).to_string(index=False), "\n")
    print(auto.round(3).to_string(index=False), "\n")
    ev, res = fundamentals_vs_moves()
    ev.to_csv(OUT / "quarterly_events.csv", index=False)
    res.to_csv(OUT / "fundamentals_vs_moves.csv", index=False)
    print(res.round(2).to_string(index=False))
    print(f"\n{int(res.beyond_noise.sum())} of {len(res)} intervals exclude zero. Saved to {OUT}")
