# Market-Regime-Aware Next-Day Stock Prediction

**A Comparative Evaluation of Macroeconomic Indicators, Market Regimes, and Machine Learning Models**

**Course:** CS6140 – Machine Learning  
**Semester:** Fall 2026  
**University:** Northeastern University – Miami Campus  
**Team Members:** Kavitha Raavi and Julian Mahe de Berdouare  
**Final report:** [docs/final_report.pdf](docs/final_report.pdf)

---

## 1. Project Overview

Predicting short-term stock returns is a challenging problem in financial machine learning because financial markets are noisy, dynamic, and non-stationary. Relationships observed during stable market conditions may not remain consistent during periods of economic uncertainty or financial stress.

This project investigates whether incorporating macroeconomic indicators, corporate fundamentals, and market regimes improves next-day stock return prediction beyond conventional stock-specific features.

We constructed a company-day dataset by integrating historical stock prices, economic indicators, and corporate financial disclosures. Gaussian Mixture Models (GMMs) were used to identify changing market conditions, while Ridge Regression, Random Forest, and AdaBoost were evaluated as predictive models.

The experimental framework emphasizes historical information availability, temporal leakage prevention, chronological validation, controlled feature comparisons, and statistical uncertainty.

Rather than focusing exclusively on prediction accuracy, this study examines whether additional financial information and greater model complexity provide meaningful improvements over simpler models and practical benchmarks.

---

## 2. Research Questions

The project investigates four primary research questions:

1. Do market-wide economic indicators improve next-day stock return predictions beyond stock-specific features?

2. Do market regime probabilities identified through Gaussian Mixture Models provide additional predictive value beyond the underlying market indicators?

3. How do Ridge Regression, Random Forest, and AdaBoost compare across different stocks and market conditions?

4. Is AdaBoost particularly susceptible to the noise present in daily financial returns?

Supplementary experiments examine the contribution of SEC company fundamentals and the ability of the regression models to rank relative stock performance.

The fourth research question is investigated indirectly through observed model behavior. A controlled noise-perturbation experiment was not conducted, limiting the conclusions that can be drawn regarding AdaBoost's sensitivity to noise.

---

## 3. Key Findings

The experimental results indicate that additional financial information and greater model complexity do not consistently improve next-day stock prediction.

- No selected model beat the always-up benchmark by more than noise on 2020-2026, and the three models could not be distinguished from each other.
- Of 108 controlled feature comparisons (macro, GMM and SEC), 4 produced 95% intervals that exclude zero, about the 5 expected by chance alone, and none repeats across models or stocks.
- GMM regimes separate quiet and volatile markets (Berkshire's average daily move rises from 0.66% in calm regimes to 1.71% in crisis regimes) but do not improve directional prediction. The result holds for 2 to 10 regimes.
- All three models mostly predict a rise (73% to 95% of days on average), which is why their accuracy tracks the always-up benchmark.
- Ridge Regression was as accurate as Random Forest and AdaBoost.
- SEC fundamental features did not improve next-day prediction. Prices react to reported numbers on the release day itself, before a filing enters the data.
- Cross-stock ranking correlations remained close to zero.

These findings emphasize the importance of historical data alignment, appropriate benchmarks, and statistical reliability when evaluating financial machine learning models.

---

## 4. Dataset Description

### 4.1 Selected Companies

The final experiments focus on three companies with distinct financial and volatility characteristics.

| Company | Ticker | Eligible Historical Observations |
|---|---|---:|
| Berkshire Hathaway | BRK-B | 4,193 |
| PepsiCo | PEP | 4,198 |
| Tesla | TSLA | 3,690 |
| **Total** | | **12,081** |

Although the original proposal considered a larger equity universe, the final study was restricted to three companies to prioritize consistent historical data alignment, methodological corrections, and controlled model comparisons.

Each observation represents an individual company on a specific trading day and incorporates company-specific and market-wide information. Separate regression models are trained for each stock.

### 4.2 Data Sources

| Source | Information Collected |
|---|---|
| Yahoo Finance | Historical stock prices, adjusted closing prices, trading volume, S&P 500 and VIX |
| FRED | Treasury yields, unemployment claims and economic indicators |
| ALFRED | Historical economic observations and revision vintages |
| SEC EDGAR | Corporate financial statements, company facts and filing histories |

### 4.3 Prediction Target

The prediction target is the next trading-day adjusted closing-price return:

$$
r_{t+1} = \frac{P_{t+1}}{P_t} - 1
$$

where $P_t$ represents the adjusted closing price on the prediction date and $P_{t+1}$ represents the adjusted closing price on the following trading day.

The models estimate continuous returns rather than directly predicting binary class labels.

Directional predictions are derived from the estimated returns:

- Positive return: upward movement.
- Zero or negative return: non-upward movement.

Prediction dates and target realization dates are maintained separately to support historically valid training and evaluation.

### 4.4 Experimental Coverage

| Description | Value |
|---|---:|
| Companies analyzed | 3 |
| Eligible historical observations | 12,081 |
| Regression model families | 3 |
| Common experimental configurations | 15 |
| Prediction days per stock and configuration | 2,974 |
| Annual final regression fits | 1,728 |
| Total generated prediction records | 428,256 |
| Comparable prediction records | 401,490 |
| Development configuration-selection period | 2015–2019 |
| Chronological evaluation period | 2020–2026 |

Prediction records represent repeated predictions across models and feature configurations and should not be interpreted as independent market observations.

---

## 5. Project Workflow

```mermaid
flowchart TD
    A[Historical Data Collection] --> B[Data Cleaning and Temporal Alignment]
    B --> C[Exploratory Data Analysis]
    B --> D[Feature Engineering]
    C --> D
    D --> E[Shared Modeling Dataset]
    E --> F[Base Feature Configurations]
    E --> G[Optional GMM Regime Features]
    F --> H[Regression Models]
    G --> H
    H --> I[Walk-Forward Validation]
    I --> J[Statistical Performance Evaluation]
    J --> K[Results and Visualizations]
```

The shared modeling framework supports consistent comparisons across regression models, feature configurations, prediction dates, and evaluation periods.

---

## 6. Data Preprocessing and Leakage Prevention

A central methodological concern in financial prediction is ensuring that information supplied to each model would have been available at the time of prediction.

The final preprocessing pipeline incorporates several corrections introduced during project development to address historical information availability and temporal leakage.

### 6.1 Point-in-Time Macroeconomic Reconstruction

Economic observations are frequently revised after their initial publication. Using retrospectively revised observations may introduce information that was unavailable at the original prediction date.

To address this issue, historical economic observations were reconstructed using ALFRED vintage information.

The reconstruction procedure:

- Evaluates historical observation dates.
- Checks vintage validity intervals.
- Applies a previous-calendar-day information cutoff.
- Retains provenance information for validation.
- Avoids relying exclusively on fixed publication-delay assumptions.

The Baa credit spread and the trade-weighted dollar index were dropped because their ALFRED history was not usable, and oil was held out because its archive begins in April 2011. The VIX comes from Yahoo Finance, using the previous day's close because the VIX settles at 4:15 pm, after the stock close.

### 6.2 SEC Fundamental Preprocessing

Corporate financial information was extracted from SEC company facts and aligned with the corresponding stock trading calendars.

The fundamental feature set includes:

- Year-over-year revenue growth.
- Profit margin.
- Financial leverage.
- Days since the latest relevant filing.

Financial observations become eligible after their filing dates rather than at the end of their accounting periods.

Revenue growth and profit margin use fiscal-year figures from the annual 10-K, so they change once a year. Financial leverage uses the latest quarterly balance sheet, and days since filing resets at every 10-Q and 10-K.

The preprocessing procedure addresses invalid records, duplicate observations, conflicting values, and differences in financial reporting conventions.

### 6.3 Temporal Leakage Prevention

| Potential Leakage Source | Methodological Response |
|---|---|
| Retrospectively revised economic observations | Point-in-time vintage reconstruction |
| Financial statements used before publication | Filing-date-based alignment |
| VIX closing-time differences | Previous available VIX close |
| Future-dependent reporting information | Removed `report_before_next_close` and the earnings-proximity part of `attention`; backward-looking report features were kept |
| GMM information entering inner validation | Separate historical GMM fits |
| Full-dataset preprocessing | Training-only clipping and scaling |
| Targets crossing the development boundary | Exclusion from configuration selection |
| Inconsistent model evaluation samples | Shared complete-case datasets |

These corrections reduce identified temporal leakage risks. However, earlier exposure to evaluation-period observations during project development cannot be reversed.

The later evaluation period is therefore described as a chronological evaluation rather than a completely untouched holdout.

---

## 7. Exploratory Data Analysis

Exploratory data analysis was conducted using the common historical development period from June 2010 through December 2019.

The analysis examined normalized stock price trajectories, daily return behavior, historical correlations, rolling volatility, and differences in financial risk across companies.

### Historical Daily Volatility

| Asset | Daily Volatility |
|---|---:|
| Tesla | 3.244% |
| Berkshire Hathaway | 1.106% |
| S&P 500 | 0.908% |
| PepsiCo | 0.887% |

Tesla exhibited substantially higher volatility than the other assets, while Berkshire Hathaway demonstrated the strongest contemporaneous correlation with the S&P 500.

These observations motivated the investigation of stock-specific models, macroeconomic indicators, market regime identification, and training procedures designed to reduce the influence of extreme observations.

Further development-period checks (`src/eda_stock_profiles.py`, outputs in `results/eda/`) support the choice of stocks and features:

- A screen of twelve candidate stocks on 2010-2019 data (`src/eda_stock_screen.py`, report Figure 10) shows why these three: Berkshire follows the market far more than any other candidate, PepsiCo is a quiet staple whose biggest own moves cluster on earnings days, and Tesla follows the market least and moves most on other news.
- Berkshire Hathaway behaves like the market (beta 0.99, 67% of daily variance explained by the S&P 500), PepsiCo is the low-noise, defensive stock (beta 0.52), and Tesla is the high-noise, news-driven stock (beta 1.29, but only 13% of daily variance explained by the market).
- The size of a daily move carries over to the next day (autocorrelation of absolute returns 0.12 to 0.25) while its direction barely does (−0.13 to 0.00), which makes regimes plausible as a risk measure and direction hard to predict.
- Changes in reported quarterly numbers line up with the stock's move on the release day (rank correlation 0.30 pooled, 0.43 for PepsiCo), not with the level of the numbers or with the quarter as a whole.

Development-period visualizations are available under:

```text
results/figures/development/
results/figures/eda/
```

---

## 8. Feature Engineering

The final shared feature pool contains 31 candidate features spanning stock-specific information, macroeconomic indicators, corporate fundamentals, and raw GMM inputs.

### 8.1 Stock-Specific Features

Stock-specific features capture historical price behavior, trading activity, volatility, and relationships with broader market movements.

Representative features include:

- Overnight price gaps.
- Historical returns over multiple horizons.
- Rolling return volatility.
- Relative trading volume.
- Distance from historical price highs.
- Historical market correlation.
- Trading-session spacing.

### 8.2 Macroeconomic Features

The macroeconomic feature pool includes:

- Lagged VIX.
- Five-day VIX change.
- Implied-minus-realized volatility.
- One-day S&P 500 return.
- Twenty-one-day S&P 500 return.
- Twenty-one-day Treasury yield change.
- Treasury yield curve slope.
- Four-week change in unemployment claims.

### 8.3 Corporate Fundamental Features

Corporate fundamentals provide information about company performance, financial structure, and disclosure recency.

The final fundamental feature set includes revenue growth, profit margin, financial leverage, and days since filing.

### 8.4 Experimental Feature Configurations

| Configuration | Description |
|---|---|
| V1 | Historical price movements |
| V2 | Risk and position features |
| V3 | Core stock-specific features |
| V5 | Core features with quarterly trend replacing recent reversal |
| V7 | All stock-specific features |
| M1 | Core features with market macroeconomic indicators |
| M2 | Core features with rates and economic indicators |
| M3 | Core features with all macroeconomic indicators |
| S1 | Core features with SEC fundamentals |
| S2 | Core features with macroeconomic and SEC fundamentals |

The ten base configurations are supplemented by five GMM-related variants, resulting in 15 common experimental configurations.

Ridge Regression additionally includes three interaction configurations. These configurations are excluded from the common cross-model comparisons to maintain comparability.

---

## 9. Machine Learning Methodology

### 9.1 Gaussian Mixture Models

Gaussian Mixture Models provide a probabilistic representation of changing market conditions.

Unlike hard clustering approaches, GMMs estimate the probability that an observation belongs to each mixture component.

The market regime model uses four inputs:

- Log-transformed VIX.
- Log-transformed 21-day annualized S&P 500 volatility.
- 63-day S&P 500 return.
- 63-day change in the ten-year Treasury yield.

The primary GMM specification uses:

| Parameter | Value |
|---|---|
| Number of components | 3 |
| Covariance type | Full |
| Initialization restarts | 10 |
| Random seed | 0 |

Components are ordered according to mean VIX and interpreted as calm, elevated, and crisis market conditions.

Posterior probabilities for the elevated and crisis components are incorporated as optional regression features. The calm probability is implicit because the component probabilities sum to one.

A two-component sensitivity analysis is also included.

The experimental design compares base features, base features with raw GMM inputs, and base features with GMM-derived probabilities. This allows the contribution of the regime representation to be distinguished from the contribution of its underlying inputs.

### 9.2 Ridge Regression

Ridge Regression serves as the regularized linear baseline.

L2 regularization reduces coefficient instability associated with correlated predictors and provides a simpler reference model against which nonlinear approaches can be evaluated.

Nineteen logarithmically spaced regularization parameters ranging from 0.01 to $10^7$ are evaluated.

### 9.3 Random Forest

Random Forest combines randomized regression trees to capture nonlinear relationships and interactions among financial predictors.

The implementation uses:

- 100 regression trees.
- Maximum feature fraction of 0.7.
- Random seed of 42.

The following hyperparameter combinations are evaluated:

| Maximum Depth | Minimum Samples per Leaf |
|---:|---:|
| 3 | 20 |
| 5 | 20 |
| 5 | 50 |
| 8 | 50 |

Restricting tree depth and minimum leaf size helps control model complexity in a noisy prediction environment.

### 9.4 AdaBoost

AdaBoost sequentially trains weak learners while increasing emphasis on observations that are difficult to predict.

The regression implementation uses shallow decision trees and evaluates whether boosting provides additional predictive value in financial return prediction.

| Parameter | Values |
|---|---|
| Number of estimators | 100 |
| Maximum tree depth | 2, 3 |
| Learning rate | 0.01, 0.1 |
| Minimum samples per leaf | 20 |
| Loss function | Linear |
| Random seed | 42 |

The model's observed behavior is also examined in relation to the research question concerning financial noise.

---

## 10. Validation and Statistical Evaluation

### 10.1 Walk-Forward Validation

An annual expanding-window validation framework preserves the chronological structure of the dataset.

For each prediction year:

1. Historical training observations are restricted to targets realized before the prediction year.
2. The preceding year is used for inner validation.
3. Hyperparameters are selected using validation mean squared error.
4. The selected model is refitted on all eligible historical training observations.
5. Predictions are generated for the corresponding test year.

For GMM-based configurations, separate historical regime fits are used during inner validation and final annual training.

This prevents the inner validation period from influencing the GMM used for hyperparameter selection.

### 10.2 Training Preprocessing

Training features are clipped using the first and ninety-ninth percentiles estimated from the relevant training subset.

Training targets are clipped at the training mean plus or minus three sample standard deviations.

Validation and evaluation targets remain unchanged.

Scaling parameters, where applicable, are fitted using historical training observations rather than the complete dataset.

### 10.3 Configuration Selection

The development period covers 2015–2019, while the chronological evaluation period covers 2020–2026.

The final prediction date of 2019 has a target realized in January 2020. This observation is excluded from development configuration selection.

| Period | Prediction Days per Configuration |
|---|---:|
| Development descriptive analysis | 1,258 |
| Development configuration selection | 1,257 |
| Chronological evaluation | 1,716 |

Configurations are selected using development directional accuracy, followed by MAE and configuration identifiers as tie-breaking criteria.

### 10.4 Evaluation Metrics

The evaluation framework includes:

- Directional accuracy.
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Directional improvement over the always-up benchmark.
- MAE comparison against the historical training-mean benchmark.
- MAE comparison against the zero-return benchmark.
- Regime-specific prediction performance.
- Cross-stock Spearman rank correlation.

### 10.5 Reference Benchmarks

| Benchmark | Description |
|---|---|
| Always-up | Predicts an upward movement on every prediction date |
| Training mean | Predicts the historical mean return estimated from eligible training observations |
| Zero return | Predicts no change in adjusted closing price |

These benchmarks provide context for interpreting the performance of the machine learning models.

### 10.6 Statistical Reliability

Paired moving-block bootstrap confidence intervals are used to evaluate uncertainty in model and feature comparisons.

| Parameter | Value |
|---|---|
| Block size | 20 observations |
| Bootstrap replications | 2,000 |
| Confidence level | 95% |
| Random seed | 0 |

The paired procedure compares performance on matching prediction dates and approximately accounts for temporal dependence.

No multiple-comparison adjustment is applied. Individual confidence intervals are therefore interpreted as nominal and exploratory rather than definitive evidence of predictive superiority.

---

## 11. Experimental Results

### 11.1 Overall Directional Accuracy

The following results correspond to configurations selected using the development period and evaluated during 2020–2026.

| Stock | Ridge Regression | Random Forest | AdaBoost | Always-Up |
|---|---:|---:|---:|---:|
| BRK-B | 52.10% | 52.51% | **53.67%** | 53.21% |
| PEP | **51.34%** | **51.34%** | 50.17% | 51.63% |
| TSLA | **53.50%** | 52.86% | 52.27% | 52.21% |

![Selected model directional accuracy](results/figures/final/01_model_accuracy.png)

None of the selected models beat always-up by more than noise. Berkshire AdaBoost has the highest point estimate, but it predicts a rise on 97% of evaluation days, so its accuracy is close to the always-up benchmark. It was selected with a 2015-2019 edge of 4.77 points that fell to 0.47 in 2020-2026, which shows how picking the best of 15 configurations overstates a model.

All selected PepsiCo models underperformed the always-up benchmark.

The results do not establish a consistently superior regression model.

### 11.2 Return Prediction Error

| Stock | Model | MAE | RMSE |
|---|---|---:|---:|
| BRK-B | Ridge Regression | 0.0088 | 0.0130 |
| BRK-B | Random Forest | 0.0088 | 0.0130 |
| BRK-B | AdaBoost | 0.0087 | 0.0128 |
| PEP | Ridge Regression | 0.0092 | 0.0140 |
| PEP | Random Forest | 0.0092 | 0.0140 |
| PEP | AdaBoost | 0.0092 | 0.0140 |
| TSLA | Ridge Regression | 0.0290 | 0.0405 |
| TSLA | Random Forest | 0.0290 | 0.0405 |
| TSLA | AdaBoost | 0.0290 | 0.0405 |

The reported errors are expressed in decimal return units and rounded to four decimal places.

Tesla exhibits substantially larger prediction errors, consistent with its higher historical volatility. Differences among models are comparatively small.

### 11.3 Directional Accuracy and Statistical Uncertainty

![Directional accuracy confidence intervals](results/figures/final/02_accuracy_confidence_intervals.png)

Although several selected configurations achieved positive point-estimate improvements, none demonstrated a strictly positive 95% confidence interval against the always-up benchmark.

All nine selected pairwise model comparisons also produced confidence intervals that included zero.

These results illustrate why directional accuracy above 50% does not necessarily establish reliable predictive value.

### 11.4 Macroeconomic Feature Contribution

![Macroeconomic feature contribution](results/figures/final/03_macro_contribution.png)

Two of 27 macro comparisons produced intervals that exclude zero, both for Berkshire Hathaway AdaBoost.

For example, adding market macroeconomic features to the core AdaBoost configuration improved directional accuracy by approximately 1.11 percentage points.

However, the benefits were not consistent across companies or regression models.

### 11.5 Market Regime Contribution

![GMM feature contribution](results/figures/final/04_gmm_contribution.png)

![GMM probabilities compared with raw market inputs](results/figures/final/05_gmm_vs_raw.png)

GMM-derived probabilities did not consistently improve prediction relative to the base configurations or their underlying market inputs.

One notable comparison involved Berkshire Hathaway Ridge Regression using the core feature configuration, where GMM probabilities improved directional accuracy over raw GMM inputs by approximately 1.52 percentage points.

This isolated improvement should be interpreted cautiously because of the number of experimental comparisons conducted.

### 11.6 SEC Fundamental Contribution

![SEC fundamental feature contribution](results/figures/final/06_sec_contribution.png)

Corporate fundamental features did not provide consistent improvements in next-day directional prediction.

Prices react to changes in reported numbers on the release day itself, and the growth and margin features are fiscal-year figures that change once a year, so there is little left for a next-day model to use.

Longer forecasting horizons may provide a more suitable setting for investigating the contribution of these features.

### 11.7 Regime-Specific Performance

| Market Regime | BRK-B Mean Absolute Return | PEP Mean Absolute Return | TSLA Mean Absolute Return |
|---|---:|---:|---:|
| Calm | 0.661% | 0.691% | 2.138% |
| Elevated | 0.981% | 0.887% | 3.000% |
| Crisis | 1.705% | 1.727% | 4.082% |

The table summarizes full-period realized return magnitudes.

![Regime-specific model performance](results/figures/final/07_regime_performance.png)

Return magnitudes increased across the identified market regimes for all three stocks.

This suggests that the GMM captured meaningful differences in market risk. However, these differences did not consistently translate into improved directional prediction.

### 11.8 Cross-Stock Ranking

![Cross-stock ranking performance](results/figures/final/08_cross_stock_ranking.png)

| Model | Mean Spearman Correlation |
|---|---:|
| Ridge Regression | 0.0117 |
| Random Forest | 0.0169 |
| AdaBoost | 0.0230 |

All selected ranking confidence intervals include zero.

The small equity universe also limits the resolution of daily ranking comparisons.

### 11.9 Summary of Feature Comparisons

Across the 108 evaluation-period feature comparisons:

- Three produced positive nominal confidence intervals excluding zero.
- One produced a negative nominal confidence interval excluding zero.
- The remaining comparisons did not establish a directional accuracy difference under the nominal confidence interval criterion.

With 108 comparisons at the 95% level, about 5 would exclude zero by chance alone, so 4 is consistent with chance. Because no multiple-comparison adjustment was applied, these isolated findings should not be interpreted as conclusive evidence of predictive superiority.

### 11.10 Sensitivity: Number of Regimes

Refitting the GMM with 2 to 10 components and rerunning Ridge on the core configuration (`src/cluster_count_sweep.py`, outputs in `results/sensitivity/cluster_count/`) gives 2020-2026 accuracy between 50.6% and 53.3% for every choice, and none of the 81 comparisons against the base configuration excludes zero. Only 2, 3, 4 and 7 components give stable fits across restarts.

---

## 12. Repository Structure

The repository is organized around data acquisition, preprocessing, modeling, evaluation, and research documentation.

```text
CS6140-ML-Final-Project/
│
├── data/
│   ├── raw/
│   │   ├── prices/
│   │   ├── fred/
│   │   ├── fred_vintages/
│   │   └── sec/
│   │
│   └── processed/
│       ├── fred_final/
│       ├── fred_point_in_time/
│       ├── fundamentals/
│       ├── modeling/
│       ├── regimes/
│       └── final/
│
├── src/
│   ├── build_fred_point_in_time.py
│   ├── build_modeling_table.py
│   ├── sec_fundamental_features.py
│   ├── feature_sets.py
│   ├── regimes.py
│   ├── build_shared_dataset.py
│   ├── check_shared_pipeline.py
│   ├── shared.py
│   ├── ensemble_shared.py
│   ├── eda_analysis.py
│   ├── eda_stock_profiles.py
│   ├── eda_stock_screen.py
│   ├── eda_development_figures.py
│   ├── ridge_baseline.py
│   ├── random_forest.py
│   ├── adaboost.py
│   ├── regime_analysis.py
│   ├── cluster_count_sweep.py
│   ├── check_prediction_alignment.py
│   ├── final_model_analysis.py
│   └── final_visualizations.py
│
├── results/
│   ├── audit/
│   ├── ridge/
│   ├── random_forest/
│   ├── adaboost/
│   ├── final_analysis/
│   ├── eda/
│   ├── sensitivity/
│   └── figures/
│       ├── development/
│       └── final/
│
├── docs/
│   └── final_report.pdf
├── run_all.py
├── RUNNING.md
├── requirements.txt
└── README.md
```

Additional data acquisition, preprocessing, and audit scripts are retained in the repository to document the development process.

The structure above highlights the principal components of the final experimental pipeline rather than listing every repository file.

---

## 13. Installation and Environment Setup

### 13.1 Prerequisites

- Python 3.12 or 3.13 (see below for newer versions).
- Git.
- About 250 MB of free space for the repository and the generated prediction files.

No internet connection or API key is needed to reproduce the results: all raw data snapshots are committed under `data/raw/`. Internet access and a FRED API key are only needed to refresh the raw data (Section 14).

Python 3.14.3 was used in the local environment for the final ensemble experiments and combined analysis. `requirements.txt` pins the package versions that reproduce every committed result; they install on Python 3.12 and 3.13. On Python 3.14 or newer, follow the alternative in `RUNNING.md`.

### 13.2 Clone the Repository

```bash
git clone https://github.com/KavithaR07/CS6140-ML-Final-Project.git
cd CS6140-ML-Final-Project
git checkout integration
```

The `integration` branch is the submission branch. It contains the final preprocessing, modeling, and evaluation implementations.

### 13.3 Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 13.4 Install Required Dependencies

```bash
python -m pip install -r requirements.txt
```

The principal Python libraries used in the project are:

| Library | Purpose |
|---|---|
| NumPy | Numerical computation |
| pandas | Data manipulation and temporal alignment |
| SciPy | Statistical and numerical utilities |
| scikit-learn | Regression models, preprocessing and GMM |
| Matplotlib | Experimental visualizations |
| requests | External data acquisition (only for refreshing the raw data) |

Verify the environment:

```bash
python -m pip check
```

```bash
python -c "import numpy, pandas, scipy, sklearn, matplotlib; print('Environment check passed')"
```

Random Forest and AdaBoost results depend on the scikit-learn version, so the pinned versions are required for exact numerical reproduction. `RUNNING.md` explains this and lists the verified environments.

---

## 14. Dataset Access and Acquisition

The project obtains historical data from publicly accessible financial and economic data providers.

The raw data snapshots behind every reported result are committed under `data/raw/`, so nothing needs to be downloaded to reproduce them. The sources below are only needed to refresh the data. Newly downloaded observations may differ because of provider revisions, adjusted-price updates, archival coverage, or changes in corporate financial disclosures.

### 14.1 Yahoo Finance

Historical stock and market data are downloaded from Yahoo Finance by `src/download_data.py`, which uses only the Python standard library. The same script downloads the FRED series and the SEC files.

The equity tickers are:

```text
BRK-B
PEP
TSLA
```

The broader market inputs include:

```text
^GSPC
^VIX
```

Data provider: https://finance.yahoo.com/

### 14.2 FRED and ALFRED

Economic data and historical vintages are available through the Federal Reserve Bank of St. Louis.

Data providers:

- FRED: https://fred.stlouisfed.org/
- ALFRED: https://alfred.stlouisfed.org/

FRED API registration:

https://fred.stlouisfed.org/docs/api/api_key.html

Configure the API key as an environment variable.

Windows PowerShell:

```powershell
$env:FRED_API_KEY = "YOUR_FRED_API_KEY"
```

macOS or Linux:

```bash
export FRED_API_KEY="YOUR_FRED_API_KEY"
```

API credentials must not be committed to version control.

### 14.3 SEC EDGAR

Corporate financial statements and filing information are obtained through SEC EDGAR.

Data provider:

https://www.sec.gov/edgar

API documentation:

https://www.sec.gov/search-filings/edgar-application-programming-interfaces

Requests should include an appropriate identifying user agent and comply with SEC fair-access requirements.

### 14.4 Historical Input Files

The historical input data are organized under:

```text
data/raw/prices/
data/raw/fred/
data/raw/fred_vintages/
data/raw/sec/
```

The repository's historical data acquisition scripts and associated audit files support reconstruction of these inputs.

The point-in-time FRED reconstruction also uses an earlier reconstruction file for its comparison audit:

```text
data/processed/fred_point_in_time/fred_point_in_time_combined.csv
```

This dependency must be available when running the corresponding reconstruction and comparison procedure.

All of these snapshots are committed, so the pipeline runs from them directly.

A fresh download should not be assumed to reproduce the archived numerical results exactly.

---

## 15. Reproducing the Final Experiments

All commands should be executed from the repository root after installing dependencies. `python run_all.py` runs the full pipeline in one command (Section 16).

### Step 1: Reconstruct Point-in-Time Economic Data

```bash
python src/build_fred_point_in_time.py
```

This step reconstructs historically available macroeconomic observations and generates associated validation and provenance information.

### Step 2: Build the Modeling Tables

```bash
python src/build_modeling_table.py
```

This integrates historical market information, stock prices, and economic indicators into company-specific modeling tables.

### Step 3: Generate SEC Fundamental Features

```bash
python src/sec_fundamental_features.py
```

This extracts and aligns historically available corporate financial information.

### Step 4: Generate Market Regime Features

```bash
python src/regimes.py
```

This generates the historical GMM representations used in the primary and sensitivity-analysis configurations.

### Step 5: Construct and Validate the Shared Dataset

```bash
python src/build_shared_dataset.py
python src/check_shared_pipeline.py
```

These scripts construct the shared complete-case modeling datasets and validate the consistency of the modeling pipeline.

### Step 6: Perform Exploratory Data Analysis

```bash
python src/eda_analysis.py
python src/eda_stock_profiles.py
python src/eda_stock_screen.py
python src/eda_development_figures.py
```

Development-period visualizations are generated under:

```text
results/figures/development/
```

The stock-profile, autocorrelation and reported-numbers tables are written to `results/eda/`.

### Step 7: Train the Regression Models

```bash
python src/ridge_baseline.py
python src/random_forest.py
python src/adaboost.py
python src/cluster_count_sweep.py
```

The scripts perform chronological hyperparameter selection, annual model refitting, and prediction generation.

Model outputs are stored under:

```text
results/ridge/
results/random_forest/
results/adaboost/
results/sensitivity/cluster_count/
```

### Step 8: Generate Regime-Specific Analysis

```bash
python src/regime_analysis.py results/ridge/predictions.csv
python src/regime_analysis.py results/random_forest/predictions.csv
python src/regime_analysis.py results/adaboost/predictions.csv
```

These commands evaluate regression model performance across the identified market regimes.

### Step 9: Validate Prediction Alignment

```bash
python src/check_prediction_alignment.py
```

This diagnostic examines prediction-date alignment, target-date alignment, and realized return consistency.

The combined analysis performs additional alignment checks across the common experimental configurations.

### Step 10: Generate Combined Statistical Analysis

```bash
python src/final_model_analysis.py
```

This script generates cross-model comparisons, development configuration selection, feature contribution analysis, regime-specific evaluation, cross-stock ranking analysis, and paired bootstrap confidence intervals.

### Step 11: Generate Final Visualizations

```bash
python src/final_visualizations.py
```

Final evaluation visualizations are generated under:

```text
results/figures/final/
```

Execution time depends on hardware, data availability, and model-training performance. The complete experiment includes a substantial number of annual model fits and hyperparameter evaluations.

---

## 16. Complete Execution Sequence

The complete pipeline, from the committed raw data to the final figures, can be executed with a single command that stops at the first failing step:

```bash
python run_all.py
```

`RUNNING.md` lists each step's inputs and outputs, the expected run time, and the `--skip-data` and `--only-analysis` options.

The individual scripts can also be executed in the following order:

```bash
python src/build_fred_point_in_time.py
python src/build_modeling_table.py
python src/sec_fundamental_features.py
python src/regimes.py
python src/build_shared_dataset.py
python src/check_shared_pipeline.py
python src/eda_analysis.py
python src/eda_stock_profiles.py
python src/eda_stock_screen.py
python src/eda_development_figures.py
python src/ridge_baseline.py
python src/random_forest.py
python src/adaboost.py
python src/cluster_count_sweep.py
python src/regime_analysis.py results/ridge/predictions.csv
python src/regime_analysis.py results/random_forest/predictions.csv
python src/regime_analysis.py results/adaboost/predictions.csv
python src/check_prediction_alignment.py
python src/final_model_analysis.py
python src/final_visualizations.py
```

### Regenerating Results Without Retraining

If the original prediction files and required regime-analysis outputs are already available, the final statistical analysis and visualizations can be regenerated without retraining the regression models.

```bash
python src/check_prediction_alignment.py
python src/final_model_analysis.py
python src/final_visualizations.py
```

This workflow is useful when reviewing the final results or regenerating research figures from existing model predictions.

---

## 17. Generated Results and Outputs

### 17.1 Statistical Analysis Files

The combined analysis generates 14 structured CSV files.

| Output File | Records |
|---|---:|
| `all_model_scores.csv` | 405 |
| `selected_configurations.csv` | 9 |
| `selected_model_results.csv` | 27 |
| `model_comparisons.csv` | 405 |
| `selected_model_comparisons.csv` | 27 |
| `macro_comparison.csv` | 81 |
| `gmm_comparison.csv` | 189 |
| `sec_comparison.csv` | 54 |
| `regime_performance.csv` | 1,215 |
| `selected_regime_performance.csv` | 81 |
| `cross_stock_ranking_daily.csv` | 133,830 |
| `cross_stock_ranking.csv` | 135 |
| `selected_ranking_configurations.csv` | 3 |
| `selected_ranking_results.csv` | 9 |

These files are stored under:

```text
results/final_analysis/
```

### 17.2 Final Visualizations

| File | Description |
|---|---|
| `01_model_accuracy.png` | Selected directional accuracy comparison |
| `02_accuracy_confidence_intervals.png` | Directional improvement and uncertainty |
| `03_macro_contribution.png` | Macroeconomic feature contribution |
| `04_gmm_contribution.png` | GMM feature contribution |
| `05_gmm_vs_raw.png` | GMM probabilities compared with raw inputs |
| `06_sec_contribution.png` | SEC fundamental contribution |
| `07_regime_performance.png` | Regime-specific prediction performance |
| `08_cross_stock_ranking.png` | Cross-stock ranking performance |

The visualizations are stored under:

```text
results/figures/final/
```

Large intermediate prediction files can be regenerated using the corresponding model-training scripts.

---

## 18. Research Limitations

### Limited Equity Universe

The final study includes three companies rather than the larger equity universe considered in the original proposal. This limits generalizability and introduces potential stock-selection and survivorship effects.

### Historical Data Availability

Although vintage-based reconstruction improves historical alignment, archival coverage differs across economic indicators. Complete-case filtering also reduces the number of eligible observations.

Historical adjusted prices, early market closes, and unexpected trading-session changes remain potential timing limitations.

### Corporate Financial Reporting

Accounting definitions and financial reporting conventions differ across companies.

For example, Berkshire Hathaway's reported profitability is affected by investment portfolio gains, which complicates direct interpretation of its profit margin.

### Prior Evaluation Exposure

Several methodological corrections were introduced after initial experiments. Although the final configuration-selection procedure excludes evaluation-period targets, earlier exposure to later-period observations cannot be reversed.

### Market Regime Stability

Market regime definitions can change across annual historical GMM fits.

The crisis regime also contains relatively few observations, limiting the reliability of regime-specific comparisons.

Bootstrap blocks constructed from regime-filtered observations may contain dates that are not consecutive trading days.

### Noise Sensitivity

The selected Tesla AdaBoost configuration predicts upward movement on approximately 99.94% of evaluation days.

While this demonstrates a limitation in its observed predictive behavior, it does not establish that AdaBoost is inherently more sensitive to financial noise.

A controlled noise-perturbation experiment would be required to investigate this question directly.

### Statistical Uncertainty

The study includes multiple feature and model comparisons without multiplicity adjustment. Isolated nominal improvements should therefore be interpreted cautiously.

### Practical Trading Considerations

The experimental framework does not incorporate transaction costs, bid-ask spreads, turnover, execution constraints, or portfolio risk.

Directional prediction accuracy should not be interpreted as evidence of profitable trading.

---

## 19. Conclusion and Future Work

This project investigated whether macroeconomic information, corporate fundamentals, and probabilistic market regimes improve next-day stock return prediction.

The results suggest that market regimes capture meaningful differences in realized return magnitudes, but their contribution to directional prediction remains limited and inconsistent. This holds for 2 to 10 regimes.

Neither macroeconomic features nor corporate fundamentals produced reliable gains: across 108 controlled feature comparisons, the number of intervals excluding zero was about what chance alone would give.

Ridge Regression remained competitive with Random Forest and AdaBoost, indicating that greater model complexity does not necessarily translate into improved financial prediction.

An important outcome of this project is the recognition that historical information availability, appropriate validation procedures, meaningful benchmarks, and statistical uncertainty are fundamental to evaluating financial machine learning systems.

Future research could investigate:

- A larger and more diverse equity universe.
- A genuinely untouched evaluation period.
- Weekly and monthly forecasting horizons.
- Alternative regime models, including Hidden Markov Models.
- Controlled noise-sensitivity experiments.
- Multiple-comparison adjustments.
- Transaction-cost-aware trading simulations.
- Portfolio-level risk and performance evaluation.

The project is intended for academic research and should not be interpreted as a validated trading system or investment recommendation.

---

## 20. Team Contributions

### Kavitha Raavi

Repository setup and documentation; FRED vintage download and ALFRED point-in-time preprocessing with validation audits; SEC data cleaning and fundamental features; development-period EDA; Random Forest and AdaBoost, including the shared ensemble tuning code; prediction alignment checks; the combined cross-model analysis, cross-stock ranking and some figures; the selection-boundary correction; the first report draft and the final README.

### Julian Mahe de Berdouare

Raw data collection (prices, FRED and SEC); modeling tables, feature catalog and the frozen feature sets; extending the point-in-time FRED build to the S&P 500 calendar from 2005; the shared dataset, walk-forward, tuning and block-bootstrap scoring code; GMM regimes; Ridge baseline; regime analysis and the regime-count sensitivity check; the leakage fixes for report-timing features, VIX timing and GMM tuning; some figures; end-to-end integration and reproducibility; the final report draft.

### Shared Contributions

Both team members contributed to research design, methodological decisions, historical information availability review, feature configuration development, temporal leakage prevention, model integration, performance evaluation, interpretation of experimental findings, and preparation of the final report and presentation.

The final contributions reflect the implemented project rather than the preliminary division of responsibilities described in the original proposal.

---

## 21. GitHub Collaboration

The project was developed collaboratively using individual development branches and integration branches.

The development process involved iterative implementation, methodological review, correction of identified limitations, model retraining, and integration of experimental results.

Representative development commits include:

| Commit | Contribution |
|---|---|
| `e56ff17` | FRED and SEC preprocessing corrections and development-period EDA |
| `c105099` | Chronological tuning, VIX lag and regime analysis |
| `6e975ca` | Random Forest and AdaBoost integration |
| `7442f7d` | Historical GMM validation alignment |
| `f6e1144` | Retrained Random Forest and AdaBoost results |
| `4b29ece` | Final statistical analysis, model comparisons and visualizations |
| `2af8ad5` | End-to-end run script, pinned versions and run guide |
| `ef410f2` | Final README merged into the integration branch |
| `b71b696` | Final report, regime-count sensitivity check and development-period stock profiles |

The commit history documents the evolution of the research pipeline and the methodological corrections introduced throughout development.

Individual development branches supported parallel implementation, while integration work enabled consistent feature definitions, shared validation procedures, and combined model evaluation.

---

## 22. Reproducibility

The project was implemented and executed by both team members in their respective development environments. The preprocessing, model training, evaluation, statistical analysis, and visualization components were developed collaboratively using a shared experimental framework.

The final combined analysis successfully validated 401,490 comparable prediction records and generated 14 structured statistical analysis files and eight final evaluation visualizations.

Reproducibility is supported through:

- Modular Python implementations.
- Documented installation and execution instructions.
- Shared feature definitions and modeling datasets.
- Consistent prediction targets and evaluation periods.
- Historical data alignment and temporal leakage prevention.
- Chronological hyperparameter selection.
- Fixed random seeds.
- Structured experimental outputs.
- Git-based version control and collaborative development.

`python run_all.py` runs the full pipeline from the committed raw data to the final figures in about 45 minutes, with no internet connection or API key. A run from a fresh clone with the versions pinned in `requirements.txt` rebuilt every processed data file byte for byte and matched every committed result file to within 1e-16. Random Forest and AdaBoost results depend on the scikit-learn version, which is why the versions are pinned; `RUNNING.md` explains this and gives an alternative for Python 3.14 and newer.

---

## 23. References

1. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.

2. Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32.

3. Drucker, H. (1997). Improving regressors using boosting techniques. *Proceedings of the Fourteenth International Conference on Machine Learning*, 107–115.

4. Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences, 55*(1), 119–139.

5. Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67.

6. Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics, 17*(3), 1217–1241.

7. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

8. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65.

### Data Resources

- Federal Reserve Economic Data (FRED): https://fred.stlouisfed.org/
- Archival Federal Reserve Economic Data (ALFRED): https://alfred.stlouisfed.org/
- SEC EDGAR: https://www.sec.gov/edgar
- Yahoo Finance: https://finance.yahoo.com/
- Cboe Volatility Index (VIX): https://www.cboe.com/tradable_products/vix/

### Software Resources

- NumPy: https://numpy.org/
- pandas: https://pandas.pydata.org/
- SciPy: https://scipy.org/
- scikit-learn: https://scikit-learn.org/
- Matplotlib: https://matplotlib.org/

---

## 24. AI Assistance Disclosure

Generative AI tools were used to support debugging, methodological review, code refinement, documentation, and organization of research materials.

The experimental results and reported numerical values originate from locally executed project scripts.

---

**CS6140 – Machine Learning | Northeastern University | Fall 2026**