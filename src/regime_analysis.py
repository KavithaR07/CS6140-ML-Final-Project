"""How the GMM regimes relate to a model's results.

Run from the repo root:
    python src/regime_analysis.py                                    # Ridge
    python src/regime_analysis.py results/<folder>/predictions.csv   # any model saved with shared.PREDICTION_COLUMNS

Each test day gets the regime from the GMM fitted for its own year (trained on earlier days
only), the same table add_regimes() uses. Everything here describes the test years after the
fact. None of it is used to pick features or settings.

Within a regime the days aren't consecutive (crisis days are mostly 2020 and 2022), so the
block bootstrap resamples runs of 20 regime days in date order. Groups with fewer than 40
days get no interval.

Writes next to the predictions file:
    by_regime.csv          accuracy vs always-up inside each regime, with block-bootstrap intervals
    by_regime_compare.csv  each regime version minus base, inside each regime, paired
    flips.csv              share of test days where a version calls a different direction than base
    shrinkage.csv          Ridge only (needs fits.csv and coefficients.csv next to the predictions):
                           how often alpha hit the top of its grid, and how big the regime
                           coefficients are compared to the rest
Writes to results/regimes/ (the same for every model):
    moves_by_regime.csv    per stock and period: test days in each regime, average size of the
                           next-day move, share of up days
    regime_days_by_year.csv  test days in each regime, per year
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import PERIODS, STOCKS, TEST_YEARS, compare, load_dataset, load_regimes, score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PREDICTIONS = ROOT / "results" / "ridge" / "predictions.csv"
REGIME_OUT = ROOT / "results" / "regimes"
REGIMES = ["calm", "elevated", "crisis"]
GROUP = ["ticker", "model", "feature_set", "version"]


def test_day_regimes(k=3):
    """Each date's regime from the GMM fitted for that date's own year."""
    r = load_regimes(k)
    return r.loc[r["date"].dt.year == r["fit_year"], ["date", "regime"]]


def in_period(dates, period):
    first, last = PERIODS[period]
    return dates.dt.year.between(first, last)


# ---------------------------------------------------------------- model results by regime
def by_regime(preds):
    rows = []
    for key, g in preds.groupby(GROUP):
        for period in PERIODS:
            for regime in REGIMES:
                part = g[in_period(g["date"], period) & (g["regime"] == regime)]
                if len(part):
                    rows.append({**dict(zip(GROUP, key)), "period": period, "regime": regime, **score(part)})
    return pd.DataFrame(rows)


def by_regime_compare(preds):
    rows = []
    for (ticker, model, feature_set), g in preds.groupby(["ticker", "model", "feature_set"]):
        base = g[g["version"] == "base"]
        for version in [v for v in g["version"].unique() if v != "base"]:
            other = g[g["version"] == version]
            for period in PERIODS:
                for regime in REGIMES:
                    a = base[in_period(base["date"], period) & (base["regime"] == regime)]
                    b = other[in_period(other["date"], period) & (other["regime"] == regime)]
                    if len(a):
                        rows.append({"ticker": ticker, "model": model, "feature_set": feature_set, "version": version,
                                     "vs": "base", "period": period, "regime": regime, **compare(a, b)})
    return pd.DataFrame(rows)


def flips(preds):
    keys = ["ticker", "model", "feature_set", "date"]
    base = preds.loc[preds["version"] == "base", keys + ["predicted_return"]]
    m = preds[preds["version"] != "base"].merge(base, on=keys, suffixes=("", "_base"), validate="many_to_one")
    m["flip"] = (m["predicted_return"] > 0) != (m["predicted_return_base"] > 0)
    rows = []
    for key, g in m.groupby(GROUP):
        for period in PERIODS:
            part = g[in_period(g["date"], period)]
            rows.append({**dict(zip(GROUP, key)), "period": period, "days": len(part),
                         "flip_share": part["flip"].mean(),
                         "up_share_version": (part["predicted_return"] > 0).mean(),
                         "up_share_base": (part["predicted_return_base"] > 0).mean()})
    return pd.DataFrame(rows)


def ridge_shrinkage(folder):
    """How much Ridge's penalty left of the regime terms. Coefficients are per standard deviation
    of the feature, in basis points of next-day return."""
    from ridge_baseline import ALPHAS
    fits = pd.read_csv(folder / "fits.csv")
    coefs = pd.read_csv(folder / "coefficients.csv")
    fits["alpha_at_top"] = fits["alpha"] >= ALPHAS.max() * (1 - 1e-9)
    out = fits.groupby(GROUP)["alpha_at_top"].mean().rename("share_fits_alpha_at_top").to_frame()
    coefs["abs_coef_bp"] = coefs["coef"].abs() * 1e4
    is_regime = coefs["feature"].str.startswith("p_")
    out["median_abs_coef_regime_terms_bp"] = coefs[is_regime].groupby(GROUP)["abs_coef_bp"].median()
    out["median_abs_coef_other_terms_bp"] = coefs[~is_regime].groupby(GROUP)["abs_coef_bp"].median()
    return out.reset_index()


# ---------------------------------------------------------------- the regimes themselves
def moves_by_regime(regimes):
    rows = []
    for ticker in STOCKS:
        d = load_dataset(ticker)
        d = d[d["date"].dt.year.isin(TEST_YEARS)].merge(regimes, on="date", how="left", validate="one_to_one")
        assert d["regime"].notna().all()
        for period in PERIODS:
            part = d[in_period(d["date"], period)]
            for regime in REGIMES:
                r = part[part["regime"] == regime]
                rows.append({"ticker": ticker, "period": period, "regime": regime, "days": len(r),
                             "share_of_days": len(r) / len(part),
                             "mean_abs_move_pct": 100 * r["ret_next"].abs().mean(),
                             "share_up": (r["ret_next"] > 0).mean()})
    return pd.DataFrame(rows)


def regime_days_by_year(regimes):
    dates = load_dataset(STOCKS[0])["date"]
    d = regimes[regimes["date"].isin(dates) & regimes["date"].dt.year.isin(TEST_YEARS)]
    table = pd.crosstab(d["date"].dt.year.rename("year"), d["regime"]).reindex(columns=REGIMES, fill_value=0)
    return table.reset_index()


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PREDICTIONS
    path = path if path.is_absolute() else ROOT / path
    folder = path.parent
    regimes = test_day_regimes(3)

    preds = pd.read_csv(path, parse_dates=["date", "target_date"])
    preds = preds.merge(regimes, on="date", how="left", validate="many_to_one")
    if preds["regime"].isna().any():
        raise RuntimeError("Some test days have no regime")

    by_regime(preds).to_csv(folder / "by_regime.csv", index=False)
    by_regime_compare(preds).to_csv(folder / "by_regime_compare.csv", index=False)
    flips(preds).to_csv(folder / "flips.csv", index=False)
    written = ["by_regime", "by_regime_compare", "flips"]
    if (folder / "fits.csv").exists() and (folder / "coefficients.csv").exists():
        ridge_shrinkage(folder).to_csv(folder / "shrinkage.csv", index=False)
        written.append("shrinkage")
    REGIME_OUT.mkdir(parents=True, exist_ok=True)
    moves = moves_by_regime(regimes)
    moves.to_csv(REGIME_OUT / "moves_by_regime.csv", index=False)
    years = regime_days_by_year(regimes)
    years.to_csv(REGIME_OUT / "regime_days_by_year.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"Wrote {folder.relative_to(ROOT)}: {', '.join(written)}")
    print(f"Wrote {REGIME_OUT.relative_to(ROOT)}: moves_by_regime, regime_days_by_year\n")
    print(moves[moves["period"] == "2015-2026"].round(3).to_string(index=False))
    print()
    print(years.to_string(index=False))
