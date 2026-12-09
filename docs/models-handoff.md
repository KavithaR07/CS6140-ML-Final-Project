# Rerunning Random Forest and AdaBoost on the fixed data

This was the handoff for rerunning Random Forest and AdaBoost on the shared pipeline. That's done now (`src/random_forest.py`, `src/adaboost.py`). `RUNNING.md` has how to run everything.

Everything you need is on the `integration` branch. It has main, julian-dev and kavitha-dev merged. The two dev branches weren't changed.

## What changed in the data

- **FRED:** this is your ALFRED point-in-time file, now built on the S&P 500 calendar from 2005 instead of Tesla's from 2010. Values from 2010 on are identical to yours; it just goes back further, so the GMM has 2005-2009 to learn from. The script scans a 400-day window first, so it runs in under a minute.
- **VIX:** comes from the Yahoo close (`data/raw/prices/VIX.csv`). It matches ALFRED's first-published VIX on 99% of days, and ALFRED's VIX archive only starts in Nov 2010. Every VIX value is now the close from the day before. The VIX keeps updating until 4:15pm, 15 minutes after stocks close, so the same-day close wasn't fully known at 4pm. That covers `vix`, `vix_chg_5d`, `vix_minus_realized` and the GMM's VIX input. `check_shared_pipeline.py` checks it.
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
from shared import STOCKS, load_dataset, load_regimes, add_regimes, walk_forward, tuning_split, score_table, compare
from feature_sets import FEATURE_SETS, regime_versions, check_versions, REGIME_BASE_SETS, CHECK_BASE_SET

data = load_dataset("PEP")
regimes = load_regimes(3)                     # load_regimes(2) for the check
for year, train, test in walk_forward(data):
    fit, check = tuning_split(train, year)    # for picking settings: fit on `fit`, score on `check`
    # only for "+ regimes" versions (pass k=2 for the check):
    fit = add_regimes(fit, regimes, year - 1)         # picking settings: last year's GMM
    check = add_regimes(check, regimes, year - 1)
    train = add_regimes(train, regimes, year)         # final model and test: this year's GMM
    test = add_regimes(test, regimes, year)
    ...pick settings on fit/check, refit on train with them, predict test...
```

- `walk_forward` gives the same yearly expanding split as before. It trains on rows whose label is known before Jan 1 of the test year, the same purge you used.
- `tuning_split(train, year)` is the same split one year back, for picking settings. `check` is the year before the test year, and `fit` is every training row whose label is known before that year starts. It replaces the old "last 252 days" split.
- `add_regimes(rows, regimes, year)` joins the GMM fitted for that year, which only saw earlier days.
- While picking settings, use the GMM from `year - 1`. It was fit before the held-out year, so those days are new to it, the same way the test days are new to the test year's GMM. Then use `year` for the final model and the test predictions. This was your point about the inner window. There's now a 2014 fit so this works for 2015 too.

## What to run

For each model:

1. **All 10 feature sets, base version:** V1, V2, V3, V5, V7, M1, M2, M3, S1, S2.
2. **Regime comparison, 3 regimes:** on `V3 core` and `M3 core + all macro`, run three versions: base, + raw inputs, + regimes (`regime_versions(name)`).
3. **Check, 2 regimes:** `V3 core`, base vs + regimes (`check_versions()`, with `load_regimes(2)` and `k=2` in `add_regimes`).

Pick settings with `tuning_split` as above, for every version, so all three models tune the same way. Never tune on 2020-2026.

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
- Alpha is picked with `tuning_split()`, and regime versions use last year's GMM for that step.
- All 10 frozen sets (S1 and S2 included), the regime versions on V3 and M3, and the 2-regime check on V3.
- `score_table()` and `compare()` for the block-bootstrap intervals.

Ridge has two extra versions you don't need: `+ regimes x moves` and `+ regimes (2) x moves`. They add each regime probability times the overnight gap and times the days 2-5 return. A plain regime column only shifts Ridge's prediction up or down, and trees find those interactions on their own.

Outputs are in `results/ridge/`: `scores.csv`, `comparisons.csv`, `fits.csv` (alpha per yearly fit) and `coefficients.csv`. `predictions.csv` isn't committed because it's 16 MB. `python src/ridge_baseline.py` recreates it in under 2 minutes.

If you change the SEC set (Berkshire's profit margin), tell me and I'll rerun Ridge so all three models use the same sets.

What the regimes did to Ridge is written up in `docs/regime-results-notes.md`. Short version: almost nothing. Once your predictions are saved with the columns above, `python src/regime_analysis.py <your predictions.csv>` gives the same breakdown by regime for your models.

## Yours to decide

- **Berkshire's profit margin:** its GAAP net income mostly tracks its stock portfolio since 2018, so profit margin doesn't really measure the business. Keep it, drop it or adjust it, but decide before running so the sets stay frozen, and update `feature_sets.py` if you change it.
- **Cross-stock ranking:** we'd keep it out of the main results (appendix at most). With 3 stocks, each day's ranking score can only be -1, -0.5, 0.5 or 1.
- **Your old imports:** your scripts import from `ridge_baseline` and `features`. `ridge_baseline.VARIATIONS` now points at the frozen sets, and `EXCLUDED_FEATURES` isn't needed anymore since those features are gone.
- **Your scripts won't run as they are:** `MARKET_FEATURES` in `random_forest.py` still lists `baa_spread_chg_21d`, `dollar_chg_21d` and `oil_chg_21d`. Reading rows through `load_dataset()` and taking sets from `FEATURE_SETS` replaces `build_dataset()` and those lists.

## Good to know

- **The crisis regime is small.** It's about 9% of training days in the 2015 fit and about 5% in the 2019-2020 fits.
- **The crisis regime gets broader later.** As 2020 and 2022 enter the history, its average VIX drops from about 46 to about 32 in the 2022 and 2026 fits. Calm and elevated stay about the same in every fit. Worth a sentence in the report.
- **Regime tables cover every day** from late 2005 through the end of each fit year (2014 to 2026), so they cover any training window.
