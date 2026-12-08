# Rerunning Random Forest and AdaBoost on the fixed data

Everything you need is on the `integration` branch. It has main, julian-dev and kavitha-dev merged. The two dev branches weren't changed.

## What changed in the data

- **FRED:** this is your ALFRED point-in-time file, now built on the S&P 500 calendar from 2005 instead of Tesla's from 2010. Values from 2010 on are identical to yours; it just goes back further, so the GMM has 2005-2009 to learn from. The script scans a 400-day window first, so it runs in under a minute.
- **VIX:** comes from the Yahoo close (`data/raw/prices/VIX.csv`). It's a market quote known at the close, and it matches ALFRED's first-published VIX on 99% of days. ALFRED's VIX archive only starts in Nov 2010.
- **Modeling tables:** `src/build_modeling_table.py` reads `fred_final.csv` now. The old fixed-delay code is gone, so there's one FRED pipeline.
- **Removed features:**
  - `report_before_next_close` and `attention` (they used the next report's actual time, the grader's leakage point)
  - Baa spread and dollar index (your coverage finding)
  - Oil is held out too: its archive starts Apr 2011, and keeping it would push every stock's start to mid-2011.
- **SEC fundamentals:** your script, with each stock's calendar now starting in 2008 instead of 2010-06-29. The temporal validation still passes.
- **Overlap check:** redone on 2009-2019 only, so feature selection never sees 2020-2026. The pools didn't change: 15 stock features, 8 macro.

## What's in the package

| File | What it is |
|---|---|
| `data/processed/final/<TICKER>.csv` | One row per day: `date`, `target_date`, `ret_next`, `up_next` and all 31 features. Same rows for every feature set. |
| `data/processed/regimes/regimes_k3.csv` | Main regimes: `fit_year`, `date`, `p_calm`, `p_elevated`, `p_crisis`, `regime` |
| `data/processed/regimes/regimes_k2.csv` | The 2-regime check: `p_calm`, `p_stressed` |
| `src/feature_sets.py` | The frozen feature sets and the regime versions |
| `src/shared.py` | Loader, walk-forward splits, regime join and scoring with block-bootstrap intervals |
| `src/check_shared_pipeline.py` | Sanity checks plus a small worked example of how it all fits together |
| `docs/gmm-plan.md` | Why the GMM is set up the way it is |

Rows start at BRK-B Mar 2010, PEP Feb 2010 and TSLA Feb 2012. The SEC fundamentals set those starts.

## How to plug in

```python
from shared import STOCKS, load_dataset, load_regimes, add_regimes, walk_forward, score_table, compare
from feature_sets import FEATURE_SETS, regime_versions, check_versions, REGIME_BASE_SETS, CHECK_BASE_SET

data = load_dataset("PEP")
regimes = load_regimes(3)                     # load_regimes(2) for the check
for year, train, test in walk_forward(data):
    train = add_regimes(train, regimes, year)    # only for "+ regimes" versions
    test = add_regimes(test, regimes, year)      # (pass k=2 for the check)
    ...
```

- `walk_forward` gives the same yearly expanding split as before. It trains on rows whose label is known before Jan 1 of the test year, the same purge you used.
- `add_regimes(rows, regimes, year)` joins the GMM fitted for that year, which only saw earlier days.

## What to run

For each model:

1. **All 10 feature sets, base version:** V1, V2, V3, V5, V7, M1, M2, M3, S1, S2.
2. **Regime comparison, 3 regimes:** on `V3 core` and `M3 core + all macro`, run three versions: base, + raw inputs, + regimes (`regime_versions(name)`).
3. **Check, 2 regimes:** `V3 core`, base vs + regimes (`check_versions()`, with `load_regimes(2)` and `k=2` in `add_regimes`).

Tune on the last year of each training window like you already do. Never tune on 2020-2026.

Save predictions with the columns in `shared.PREDICTION_COLUMNS`:

```
ticker, model, feature_set, version, date, target_date, actual_return, predicted_return, train_mean
```

Then:
- `score_table(preds)` gives accuracy vs always-up per period, with a 95% block-bootstrap interval on the edge.
- `compare(pred_base, pred_regimes)` gives the paired difference between two versions.
- If an interval includes 0, the difference isn't distinguishable from noise.

## Ridge is done

`src/ridge_baseline.py` now runs on this package, so you can use it as a reference:

- Rows from `load_dataset()`, splits from `walk_forward()`, so training labels stop before Jan 1 of the test year.
- The alpha search follows the same rule. The rows it fits on have labels known before the 252 validation days start.
- All 10 frozen sets (S1 and S2 included), the regime versions on V3 and M3, and the 2-regime check on V3.
- `score_table()` and `compare()` for the block-bootstrap intervals.

Ridge has two extra versions you don't need: `+ regimes x moves` and `+ regimes (2) x moves`. They add each regime probability times the overnight gap and times the days 2-5 return. A plain regime column only shifts Ridge's prediction up or down, and trees find those interactions on their own.

Outputs are in `results/ridge/`: `scores.csv`, `comparisons.csv`, `fits.csv` (alpha per yearly fit) and `coefficients.csv`. `predictions.csv` isn't committed because it's 16 MB. `python src/ridge_baseline.py` recreates it in under 2 minutes.

If you change the SEC set (Berkshire's profit margin), tell me and I'll rerun Ridge so all three models use the same sets.

## Yours to decide

- **Berkshire's profit margin:** its GAAP net income mostly tracks its stock portfolio since 2018, so profit margin doesn't really measure the business. Keep it, drop it or adjust it, but decide before running so the sets stay frozen, and update `feature_sets.py` if you change it.
- **Cross-stock ranking:** we'd keep it out of the main results (appendix at most). With 3 stocks, each day's ranking score can only be -1, -0.5, 0.5 or 1.
- **Your old imports:** your scripts import from `ridge_baseline` and `features`. `ridge_baseline.VARIATIONS` now points at the frozen sets, and `EXCLUDED_FEATURES` isn't needed anymore since those features are gone.
- **Your scripts won't run as they are:** `MARKET_FEATURES` in `random_forest.py` still lists `baa_spread_chg_21d`, `dollar_chg_21d` and `oil_chg_21d`. Reading rows through `load_dataset()` and taking sets from `FEATURE_SETS` replaces `build_dataset()` and those lists.

## Good to know

- **The crisis regime is small.** It's about 9% of training days in the 2015 fit and about 5% in the 2019-2020 fits.
- **The crisis regime gets broader later.** As 2020 and 2022 enter the history, its average VIX drops from about 46 to about 31 in the 2022 and 2026 fits. Calm and elevated stay about the same in every fit. Worth a sentence in the report.
- **Regime tables cover every day** from late 2005 through the end of each fit year, so they cover any training window.
