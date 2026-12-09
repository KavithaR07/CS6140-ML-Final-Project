# What the regimes did to Ridge

Notes on how adding the GMM regimes changed the Ridge results. It's Ridge only for now. Once the RF and AdaBoost predictions are in, the same breakdown runs on them:

```
python src/regime_analysis.py results/<folder>/predictions.csv
```

All of this looks back at the test years after the fact. None of it was used to pick features or settings.

Every number here is in a CSV that `src/regime_analysis.py` writes:
- `results/ridge/`: `flips.csv`, `shrinkage.csv`, `by_regime.csv`, `by_regime_compare.csv`
- `results/regimes/`: `moves_by_regime.csv`, `regime_days_by_year.csv`

The whole-period scores are in `results/ridge/scores.csv` and `comparisons.csv`, from `src/ridge_baseline.py`. The yearly regime fits are in `results/regimes/fit_summary.csv`.

## Short version

Adding regimes barely changes Ridge. It makes almost the same calls with or without them, and no regime version is different from base by more than noise, in either period (`comparisons.csv`). The regimes do a good job splitting quiet markets from wild ones. But that's about how big the next move is, not which way it goes.

Only one version beats always guessing "up" at all: Berkshire M2, by 0.4 points in 2015-2019 (`scores.csv`). It only calls "down" on about 1% of days, and it's below always-up in 2020-2026.

## 1. Ridge makes almost the same calls

Share of test days (2015-2026) where a version calls a different direction than base (`flips.csv`). "x moves" means the regime probabilities times the overnight gap and times the days 2-5 return.

| Set | Version | BRK-B | PEP | TSLA |
|---|---|---|---|---|
| V3 | + raw inputs | 10.8% | 7.7% | 6.7% |
| V3 | + regimes | 6.1% | 5.5% | 2.7% |
| V3 | + regimes x moves | 8.9% | 12.7% | 7.5% |
| V3 | + regimes (2) | 2.8% | 3.8% | 2.5% |
| V3 | + regimes (2) x moves | 6.9% | 7.6% | 5.7% |
| M3 | + raw inputs | 5.9% | 3.6% | 3.9% |
| M3 | + regimes | 2.4% | 3.2% | 1.6% |
| M3 | + regimes x moves | 5.6% | 12.1% | 5.7% |

So the regime versions make the same call as base on at least 87% of days.

The raw GMM inputs change more calls than the plain regime columns do, and they don't help either. So the grouping isn't throwing away something useful. That market information just doesn't help Ridge with direction.

## 2. Ridge shrinks the regime terms to almost nothing

- Every year Ridge picks its penalty by holding out the year before the test year. A lot of the time it picks the strongest one. That zeroes every coefficient, so it just calls "up" every day. It happens in anywhere from 1 to 8 of the 12 yearly fits, depending on the stock and version, with or without regimes (`shrinkage.csv`).
- When the regime terms do survive, they're tiny. The biggest median is about 1.6 basis points of predicted return per standard deviation. A normal calm day for Berkshire moves about 0.66%, which is 66 basis points (`moves_by_regime.csv`).

## 3. The compare years had almost no stress

Test days in each regime (`moves_by_regime.csv`, the same for all three stocks):

| Period | Calm | Elevated | Crisis |
|---|---|---|---|
| 2015-2019 (compare) | 1019 | 238 | 1 |
| 2020-2026 (check) | 859 | 681 | 176 |

- 2015-2019 is about 81% calm and has one crisis day. That's where we compare versions, and there the regime columns barely change from day to day.
- 2020-2026 has a lot more going on. Most crisis days are in 2020 (33) and 2022 (113). 2022 only had 4 calm days the whole year (`regime_days_by_year.csv`).
- The crisis regime gets broader in later fits. Its average VIX is about 46 in the 2015 fit and about 32 in the 2022 fit (`fit_summary.csv`). So the bar for crisis is lower in 2022, which is part of why 2022 has so many crisis days.

## 4. Regimes tell you how big, not which way

Next-day moves in each regime, 2015-2026 (`moves_by_regime.csv`):

| Stock | Avg move, calm | Avg move, elevated | Avg move, crisis | Up days, calm | Up days, elevated | Up days, crisis |
|---|---|---|---|---|---|---|
| BRK-B | 0.66% | 0.98% | 1.71% | 51.1% | 55.0% | 50.8% |
| PEP | 0.69% | 0.89% | 1.73% | 50.7% | 53.4% | 55.9% |
| TSLA | 2.14% | 3.00% | 4.08% | 50.4% | 53.8% | 52.0% |

- Crisis days move a lot more than calm days. It's more than double for Berkshire and Pepsi and almost double for Tesla. That's the clustering doing its job: it splits quiet markets from wild ones.
- Direction is about a coin flip in calm markets and leans up a bit in elevated ones. Always-up already gets that lean for free, and Ridge already calls "up" on most days.

## 5. Inside each regime

From `by_regime.csv` and `by_regime_compare.csv`:

- Nothing beats always-up inside a regime in a way that holds up. Some results come out above it, but none show up in both periods. The crisis ones can't be checked against 2015-2019 at all, since 2015-2019 has one crisis day.
- Where Ridge does stand out, it's mostly worse than always-up, and mostly in elevated markets. Of the 36 base results whose interval leaves out 0, 25 are below always-up, and 16 of those 25 are in elevated markets. Up days are more common in elevated markets, so the days Ridge calls "down" there cost it.
- Berkshire on V3 is the clearest case. In elevated markets in 2020-2026, base is right 49.0% of the time vs 54.0% for always-up, and the interval is below 0.
- That's also the one spot where regimes help. `+ regimes x moves` gets 51.4% there, 2.3 points better than base, with the interval above 0. But that only gets it closer to always-up. It still doesn't beat it.
- Across all the version vs base comparisons inside regimes, 10 of 192 intervals leave out 0. With that many comparisons, around 10 would do that by chance alone, so I wouldn't read much into any single one.
- These by-regime results also depend a lot on which days land in which regime. Days near the edge between two regimes can flip, and that moves these counts around. Another reason not to lean on any single one.
- Crisis only has 177 test days, and 176 of them are from 2020 on. The crisis numbers are too noisy to say anything.

## What this means for the report

- For Ridge, research question 2 is a no. The regimes pick up risk, meaning how big tomorrow's move is likely to be, not its direction.
- The 2-regime check says the same thing, so the answer doesn't depend on picking 3.
- The elevated-market result is worth a sentence. Ridge's "down" calls cost it the most when the market is stressed but not in crisis.
- RF and AdaBoost can split on the regime directly, so they might show something Ridge can't. We should run this same breakdown on their predictions before writing that part.
