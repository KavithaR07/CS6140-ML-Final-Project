import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

project = Path(__file__).resolve().parent.parent

price_folder = project / "data" / "raw" / "prices"

output = project / "results" / "figures" / "development"

output.mkdir(parents=True, exist_ok=True)

START_DATE = pd.Timestamp("2010-06-29")
END_DATE = pd.Timestamp("2019-12-31")
EVALUATION_START = pd.Timestamp("2020-01-01")

stocks = ["TSLA", "PEP", "BRK-B", "GSPC"]

series = {}

for stock in stocks:

    df = pd.read_csv(
        price_folder / f"{stock}.csv"
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    )

    df = df.loc[
        df["date"].between(
            START_DATE,
            END_DATE
        )
    ].copy()

    if df["date"].duplicated().any():

        raise RuntimeError(
            f"Duplicate trading dates for {stock}"
        )

    df["adj_close"] = pd.to_numeric(
        df["adj_close"],
        errors="coerce"
    )

    df = df.set_index("date").sort_index()

    series[stock] = df["adj_close"]

prices = pd.concat(
    series,
    axis=1,
    join="inner"
).sort_index()

prices = prices.replace(
    [np.inf, -np.inf],
    np.nan
).dropna()

if prices.empty:

    raise RuntimeError(
        "No complete development-period prices."
    )

if (prices <= 0).any().any():

    raise RuntimeError(
        "Invalid adjusted stock prices."
    )

if prices.index.max() >= EVALUATION_START:

    raise RuntimeError(
        "Evaluation data detected in development EDA."
    )

normalized = prices / prices.iloc[0] * 100

plt.figure(figsize=(12, 6))

for stock in stocks:

    plt.plot(
        normalized.index,
        normalized[stock],
        label=stock
    )

plt.title(
    "Development Period Stock Price Trends (2010-2019)"
)

plt.xlabel("Date")
plt.ylabel("Normalized Price (Base = 100)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "stock_price_trends.png",
    dpi=300
)

plt.close()

returns = prices.pct_change(
    fill_method=None
).dropna()

correlation = returns.corr()

plt.figure(figsize=(8, 6))

plt.imshow(
    correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(range(len(stocks)), stocks)
plt.yticks(range(len(stocks)), stocks)

for i in range(len(stocks)):

    for j in range(len(stocks)):

        plt.text(
            j,
            i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title(
    "Development Period Daily Return Correlation"
)

plt.tight_layout()

plt.savefig(
    output / "stock_correlation.png",
    dpi=300
)

plt.close()

volatility = returns.rolling(
    30,
    min_periods=30
).std() * 100

plt.figure(figsize=(12, 6))

for stock in stocks:

    plt.plot(
        volatility.index,
        volatility[stock],
        label=stock
    )

plt.title(
    "Development Period 30-Day Rolling Volatility"
)

plt.xlabel("Date")
plt.ylabel("Daily Return Volatility (%)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "rolling_volatility.png",
    dpi=300
)

plt.close()

statistics = pd.DataFrame({
    "mean_daily_return_pct": returns.mean() * 100,
    "daily_volatility_pct": returns.std() * 100,
    "minimum_daily_return_pct": returns.min() * 100,
    "maximum_daily_return_pct": returns.max() * 100,
    "positive_return_pct": (returns > 0).mean() * 100,
    "total_return_pct": (
        prices.iloc[-1] / prices.iloc[0] - 1
    ) * 100
})

statistics.index.name = "ticker"

statistics.to_csv(
    output / "development_return_statistics.csv"
)

correlation.to_csv(
    output / "development_return_correlation.csv"
)

summary = pd.DataFrame([{
    "requested_start_date": START_DATE,
    "requested_end_date": END_DATE,
    "actual_start_date": prices.index.min(),
    "actual_end_date": prices.index.max(),
    "trading_dates": len(prices),
    "return_observations": len(returns),
    "evaluation_start_date": EVALUATION_START,
    "evaluation_dates_included": int(
        (prices.index >= EVALUATION_START).sum()
    )
}])

summary.to_csv(
    output / "development_eda_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("DEVELOPMENT PERIOD EDA")
print("=" * 70)

print("\nStart date:", prices.index.min())
print("End date:", prices.index.max())
print("Total trading days:", len(prices))
print("Daily return observations:", len(returns))

print(
    "Evaluation dates included:",
    int(
        (prices.index >= EVALUATION_START).sum()
    )
)

print("\nDAILY RETURN CORRELATION")
print(correlation.round(4).to_string())

print("\nDEVELOPMENT RETURN STATISTICS")
print(statistics.round(4).to_string())

print("\nGenerated figures:")

for filename in [
    "stock_price_trends.png",
    "stock_correlation.png",
    "rolling_volatility.png"
]:

    print(filename)

print("\nAll development EDA checks passed.")
print("\nOutput folder:", output)
print("\nDEVELOPMENT EDA COMPLETED")