# Running the project

Everything runs from files already in this repo. No internet or API keys needed.

## Setup

Needs Python 3.12 or 3.13 for the exact versions in `requirements.txt` (tested on 3.12, Windows 11). On 3.14 or newer, see the end of "Same numbers every time".

```
pip install -r requirements.txt
```

| Package | Used for |
|---|---|
| numpy, pandas | everything |
| scikit-learn | GMM, Ridge, Random Forest, AdaBoost |
| scipy | lining up regimes across GMM restarts (installed with scikit-learn) |
| matplotlib | figures |
| requests | only the FRED download scripts, for refreshing the raw data |

`requirements.txt` pins the exact versions the committed results came from. See "Same numbers every time" below for why that matters for Random Forest and AdaBoost.

## Run everything

From the repo root:

```
python run_all.py
```

It takes about 45 minutes on a 20-thread Windows laptop. Most of that is AdaBoost (about 20 minutes, it only uses one core), Random Forest (about 9), the SEC step (about 5) and the regime-count sweep (about 3). It stops at the first step that fails.

- `python run_all.py --skip-data` starts from the processed data that's already committed and only runs the models and analysis (about 37 minutes).
- `python run_all.py --only-analysis` rescores and redraws from saved predictions. It needs one run with the models first, since the prediction files aren't committed.

## The steps

| # | Script | What it does | Writes |
|---|---|---|---|
| 1 | `src/build_fred_point_in_time.py` | FRED values as first published on each day (ALFRED), on the S&P 500 calendar from 2005 | `data/processed/fred_final/` |
| 2 | `src/sec_fundamental_features.py` | SEC fundamentals, joined the day after each filing | `data/processed/fundamentals/` |
| 3 | `src/build_modeling_table.py` | one table per stock: prices, S&P 500, previous-day VIX, FRED, labels | `data/processed/modeling/` |
| 4 | `src/regimes.py` | GMM regimes, one fit per year 2014-2026 | `data/processed/regimes/`, `results/regimes/` |
| 5 | `src/build_shared_dataset.py` | the frozen dataset every model reads (31 features) | `data/processed/final/` |
| 6 | `src/check_shared_pipeline.py` | timing and leakage checks on steps 1-5 | prints only |
| 7 | `src/eda_modeling_table.py` | EDA charts | `results/figures/modeling_*.png` |
| 8 | `src/feature_overlap_chart.py` | feature overlap charts | `results/figures/feature_overlap_*.png` |
| 9 | `src/eda_stock_profiles.py` | stock profiles, autocorrelation, and reported numbers vs release-day moves (report Tables 1, 3 and 4) | `results/eda/` |
| 9b | `src/eda_stock_screen.py` | the twelve-stock screen behind the choice of stocks, 2010-2019 (report Figure 10) | `results/eda/stock_screen.csv`, `results/figures/eda/stock_screen.png` |
| 9c | `src/eda_development_figures.py` | next-day returns and macro inputs on development data only (report Figures 11 and 12) | `results/figures/eda/development_*.png` |
| 10 | `src/ridge_baseline.py` | Ridge, yearly walk-forward 2015-2026 | `results/ridge/` |
| 11 | `src/random_forest.py` | Random Forest, same splits (uses `src/ensemble_shared.py`) | `results/random_forest/` |
| 12 | `src/adaboost.py` | AdaBoost, same splits (uses `src/ensemble_shared.py`) | `results/adaboost/` |
| 13 | `src/cluster_count_sweep.py` | Ridge on the core set with 2 to 10 regimes, a sensitivity check (report Table D4) | `results/sensitivity/cluster_count/` |
| 14 | `src/regime_analysis.py <predictions.csv>` | accuracy inside each regime, run once per model | `by_regime*.csv`, `flips.csv` next to the predictions |
| 15 | `src/final_model_analysis.py` | all three models side by side, picked on 2015-2019 and checked on 2020-2026 | `results/final_analysis/` |
| 16 | `src/final_visualizations.py` | the 8 final figures | `results/figures/final/` |

Shared code: `src/shared.py` (loading, walk-forward splits, regime join, block-bootstrap scoring), `src/feature_sets.py` (the frozen feature sets), `src/features.py` (feature definitions).

## Where the results are

- `results/final_analysis/`: every model and feature set scored, the cross-model comparisons, and the macro, SEC and GMM comparisons
- `results/figures/final/`: the 8 final figures
- `results/<model>/`: each model's scores, version comparisons, yearly fits and breakdown by regime
- `results/eda/` and `results/sensitivity/cluster_count/`: the EDA tables and the regime-count check behind report Tables 1, 3, 4 and D4
- `docs/regime-results-notes.md`: what the regimes did to Ridge
- `docs/final_report.pdf`: the final report

Periods: 2015-2019 is where settings and configurations get compared, 2020-2026 is the check. Every interval is a 95% moving-block bootstrap (20-day blocks, 2,000 resamples).

## Not committed

`results/ridge/predictions.csv`, `results/random_forest/predictions.csv` and `results/adaboost/predictions.csv` (every test-day prediction, 16 to 18 MB each) are too big to commit. Steps 10-12 recreate them. Steps 14-16 need them.

## Same numbers every time

On the versions in `requirements.txt`, a full run from `data/raw` reproduces every committed number. We checked this from a fresh clone: every processed data file came out byte for byte the same, and every results CSV matched to within 1e-16, which is just the last printed digit. The final figures come out the same apart from a few pixels of size, since they were first drawn with a newer matplotlib.

Two things can change the numbers:

- **The scikit-learn version.** Random Forest and AdaBoost use `random_state=42`, but the random draws behind it depend on the scikit-learn version. With 1.7.2 instead of 1.10.0, Random Forest picked different settings in 14 of its 540 yearly fits, and its accuracies moved by up to 1.3 points. Ridge and the GMM came out the same on both.
- **The pandas and numpy versions, when rebuilding the data.** pandas 3.1 and numpy 2.5 rebuild the processed data with differences around 1e-13. Ridge and the regimes don't change, but Random Forest picked different settings in 1 of its 540 yearly fits (AdaBoost wasn't checked on that data).

On Python 3.14 or newer, these exact numpy and matplotlib versions don't install. Use the newest versions with scikit-learn 1.10.0 and start from the committed processed data instead:

```
pip install numpy pandas scipy scikit-learn==1.10.0 matplotlib requests
python run_all.py --skip-data
```

That also reproduces every committed result (checked with numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 and matplotlib 3.11.2).

## Refreshing the raw data (optional)

Only if you want newer data. It needs internet and two environment variables. In PowerShell:

```
$env:SEC_USER_AGENT = "Your Name you@example.com"
$env:FRED_API_KEY = "your key from fred.stlouisfed.org"
python src/download_data.py
python src/download_fred_vintages.py
python run_all.py
```

The results won't match the committed ones after that. The SEC download picks up filings made after 2026-10-31, and the build scripts still stop at 2026-10-30, so change those dates if you want the newer days in.

## Other scripts in `src/`

Downloads, audits, and earlier cleaning steps from before the shared pipeline. None of them are needed to reproduce the results.

| Scripts | What they were | Still run? |
|---|---|---|
| `download_data.py` | downloads prices, FRED and SEC into `data/raw/` | needs internet, see above |
| `download_screen_data.py` | downloads 2010-2019 prices and earnings filing dates for the twelve screened stocks into `data/raw/screen/` | needs internet |
| `check_fred_vintages.py`, `download_fred_vintages.py`, `verify_fred_historical_snapshots.py` | ALFRED coverage check, download and spot checks against the FRED API | need `FRED_API_KEY` and internet |
| `clean_fred_vintages.py`, `validate_fred_vintages.py`, `audit_fred_freshness.py` | checks on the ALFRED files | yes |
| `preprocess_data.py`, `align_fred_data.py`, `fix_fred_duplicates.py`, `validate_fred_cleaned.py` | the first FRED cleaning, with fixed release delays. Replaced by step 1 | yes |
| `audit_fred_alignment.py` | compared that first FRED cleaning against the modeling tables | no, it looks for the Baa spread, which was dropped |
| `align_sec_data.py`, `fix_sec_duplicates.py`, `check_sec_dates.py`, `validate_sec_data.py`, `inspect_sec_source_records.py` | the first SEC cleaning. Replaced by step 2 | yes |
| `eda_analysis.py` | EDA on 2009-2019 only | yes, writes `results/figures/development/` |
| `cleanup_model_results.py`, `cross_stock_ranking.py`, `validate_model_results.py` | the first Random Forest and AdaBoost run, before the shared pipeline (`results/cleaned/`) | `cleanup_model_results.py` doesn't: it needs that run's output files, which aren't in the repo. The other two run on `results/cleaned/` |
| `check_prediction_alignment.py` | checks that the three models' predictions line up day by day (step 13 checks this too) | yes, after steps 9-11 |
