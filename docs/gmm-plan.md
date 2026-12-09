# GMM plan

Notes for Kavitha. This is what we're going with for the regimes and why. Nothing's built yet, this is the plan for after the data fixes.

## What the GMM is for

It gives each trading day a market "state" using only market-wide data. Then we test whether adding that state to the models helps, which is research question 2.

## Inputs

Four, the same for every stock:

- VIX (logged), from the day before. The VIX settles at 4:15pm, after stocks close at 4:00, so the same-day value isn't known yet at the close.
- S&P 500 21-day realized volatility (logged)
- S&P 500 63-day return
- 63-day change in the 10-year yield

The Baa spread is out because of the ALFRED coverage problem you found. The yield curve slope is out too. Reasoning below.

### Why no slope

The slope barely moves day to day. It drifts over years with the rate cycle: flat in 2006-07, steep from 2009 to 2014, flat again in 2019, inverted in 2022-24. So the GMM ends up using it like a calendar. When we tried 3 regimes with the slope in, one regime was just 2005-2007 and never showed up again. That's an era, not a market state.

We also tried the slope's 63-day change instead, but then the regimes barely separate.

Without the slope, the 3 regimes come out as calm, elevated and crisis, and they show up across the years where you'd expect. Crisis is 2008-09, May 2010 and August 2011.

The slope isn't gone. It's still in the macro feature sets as a predictor, so the models can use it directly.

## How many regimes

**Main: 3 (calm, elevated, crisis).** I prefer 3 on principle. It's easier to talk about than just calm vs stressed, and without the slope it's stable and every regime means something.

**Check: 2 (calm vs stressed),** same four inputs.

The check is just to see if our answer depends on the number of regimes. It's smaller: core feature set only, all three models, with vs without regimes. If 3 and 2 agree, the result is stronger. If they don't, we say the gain is fragile instead of claiming regimes help.

We're picking 3 as the main one now, before seeing any results, and reporting both no matter what. If we picked whichever looked better on 2020-2026, that's the same test-years problem the grader took points off for.

## Overlap

Some overlap between regimes is fine. Markets don't jump cleanly from calm to crisis. The models get the regime probabilities, not hard labels, so a day that's 60% elevated and 40% crisis is real information.

What's not fine is a fit that changes every time you rerun it, or regimes that are really just time periods. The setup above avoids both.

## How it's fit (no leakage)

- Refit once per test year on every day from late 2005 through December 31 of the year before. It's the same expanding window as the models.
- Standardizing, fitting and naming the regimes all use only those earlier days. The test year never touches its own GMM.
- Each day's inputs only look backward: that day's close, and yields from the day before.
- Regimes get sorted by average VIX on every refit, so "crisis" always means the same thing.
- When the models pick their settings, they hold out the year before the test year. The regime columns for that held-out year come from the GMM fit before it, so the GMM hasn't seen those days either. That's why there's also a 2014 fit, for picking settings for 2015.
- We also tried a one-time fixed fit and a rolling 5-year window. The fixed fit can't recognize new kinds of stress, and the rolling one keeps redefining what "stressed" means. So it's expanding.

## What this means for RF and AdaBoost

- There'll be one table: fit year, date, regime probabilities. For test year Y, join only the rows from fit year Y. That covers both the training days and the test days for that year.
- 3 regimes means 2 probability columns, since they add up to 1.
- There are three versions per feature set:
  1. base
  2. base + the four raw GMM inputs
  3. base + regime probabilities

  The second one tells us whether the GMM grouping adds anything beyond the raw numbers.
- Trees can pick up interactions with the regime on their own. Plain regime columns only shift Ridge's prediction up or down, so for Ridge I'm planning a couple of interaction terms (regime probability x the overnight gap, and x the days 2-5 return).
- Every comparison gets the block bootstrap intervals from the grader's feedback.

## Before we freeze it

- Rerun the stability check on the final inputs (yfinance VIX and your ALFRED yields) once the data fixes are in. If 3 isn't stable there, we fall back to 2 as the main version and say why.
- The checks for the number of regimes and the inputs only used data through 2019. The fixed vs rolling vs expanding comparison did look at regime labels for 2015-2026, but no returns or predictions, and expanding was already the plan before that. Nothing gets tuned on 2020-2026 from here on.
- Everything goes on a new merged branch. julian-dev and kavitha-dev stay as they are.
