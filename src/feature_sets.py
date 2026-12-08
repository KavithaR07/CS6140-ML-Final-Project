"""Frozen feature sets, shared by every model (Ridge, Random Forest, AdaBoost).

Frozen on 2026-12-07, before any model was rerun on the fixed data. Everything here was
decided with development-period data only (through 2019). Don't change these after
seeing 2020-2026 results; if something has to change, write down why.

Changes from the checkpoint:
- report_before_next_close and attention are gone (they used the actual time of the next
  report). V4 and V6 were built around attention, so they're gone too; the other names are
  kept so results line up with the checkpoint.
- Baa spread and the dollar index are gone (no ALFRED archive for most of our period).
  Oil is held out (its archive starts in 2011).
- S1 and S2 add the SEC fundamentals (from src/sec_fundamental_features.py).
"""
from features import MACRO_CATALOG, STOCK_CATALOG

STOCK_POOL = [k for k, v in STOCK_CATALOG.items() if v[1] == "pool"]   # 15
MACRO_POOL = [k for k, v in MACRO_CATALOG.items() if v[1] == "pool"]   # 8

CORE = ["gap_overnight", "ret_days2to5", "vol_21d", "volume_vs_20d", "days_to_next_session"]
MACRO_MARKET = ["vix", "vix_chg_5d", "vix_minus_realized", "sp500_ret_1d", "sp500_ret_21d"]
MACRO_RATES_ECON = ["yield10_chg_21d", "curve_slope", "claims_chg_4w"]
SEC = ["revenue_growth_yoy", "profit_margin", "financial_leverage", "days_since_filing"]

# name: (features, what it tests)
FEATURE_SETS = {
    "V1 price moves": (["gap_overnight", "ret_intraday", "ret_days2to5", "ret_days6to21", "ret_days22to63"],
                       "Do price moves alone say anything?"),
    "V2 risk and position": (["vol_21d", "vol_5d_vs_63d", "range_today", "from_52w_high", "corr_63d"],
                             "Do risk and position say anything?"),
    "V3 core": (CORE, "Most independent feature of each type"),
    "V5 core, quarter trend instead of reversal": ([f if f != "ret_days2to5" else "ret_days22to63" for f in CORE],
                                                   "Short reversal vs quarter trend"),
    "V7 all stock features": (STOCK_POOL, "Does the model cope with everything?"),
    "M1 core + market macro": (CORE + MACRO_MARKET, "Does market context add to the core?"),
    "M2 core + rates and economy": (CORE + MACRO_RATES_ECON, "Does rates and economy context add?"),
    "M3 core + all macro": (CORE + MACRO_POOL, "Does all macro add?"),
    "S1 core + SEC": (CORE + SEC, "Do company fundamentals add to the core?"),
    "S2 core + all macro + SEC": (CORE + MACRO_POOL + SEC, "Does everything together add?"),
}

# ---- Regimes (research question 2) --------------------------------------------------
# The four GMM inputs, also usable as plain features (the "+ raw inputs" version)
GMM_INPUTS = ["gmm_log_vix", "gmm_log_sp500_vol21", "gmm_sp500_ret63", "gmm_yield10_chg63"]

# Regime probability columns. One is left out because they add up to 1.
REGIME_COLUMNS = {
    3: ["p_elevated", "p_crisis"],   # main version (p_calm left out)
    2: ["p_stressed"],               # check (p_calm left out)
}

# Main version (3 regimes) runs on these base sets, in three versions each.
REGIME_BASE_SETS = ["V3 core", "M3 core + all macro"]
# Check (2 regimes) runs on the core set only, base vs + regimes.
CHECK_BASE_SET = "V3 core"


def regime_versions(base_set):
    """The three versions for the main regime comparison."""
    base = FEATURE_SETS[base_set][0]
    return {
        "base": base,
        "+ raw inputs": base + GMM_INPUTS,
        "+ regimes": base + REGIME_COLUMNS[3],
    }


def check_versions():
    """The 2-regime check: core set, base vs + regimes."""
    base = FEATURE_SETS[CHECK_BASE_SET][0]
    return {"base": base, "+ regimes (2)": base + REGIME_COLUMNS[2]}


# Every column any experiment uses. A row is kept only if all of these exist, so every
# feature set and version for a stock is scored on exactly the same days.
ALL_FEATURES = sorted({f for feats, _ in FEATURE_SETS.values() for f in feats} | set(GMM_INPUTS))
