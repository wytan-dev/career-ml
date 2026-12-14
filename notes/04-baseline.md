# Baseline

## Target

The model predicts log1p(resale_price). The EDA already covered why: prices are
skewed, and the log stops a handful of expensive flats from dominating the fit.

Decision: fit on log1p(resale_price), then convert back and report every error in
S$ so the numbers mean something.

## Split

80/20, split by date rather than at random. The most recent fifth of sales becomes
the test set and everything before it is training.

A random split would put 2024 sales in training and 2022 sales in test, which
measures the wrong thing, and it would also let the model learn from the future.
Chronological is the only split that resembles how the model would be used.

Decision: chronological split at [cutoff date], which gives [n] training rows and
[n] test rows, roughly 80/20.

## Metrics

Primary is mean absolute error in S$. It answers the question a reader actually
asks: on a typical flat, how many dollars off is the model.

Secondary is RMSE on the log scale. It isn't in dollars and can't be compared with
the MAE figure, but it is comparable between versions of the model, which matters
when a change moves bias and spread in opposite directions.

Decision: report both, MAE in S$ as the headline and RMSE(log) beside it.

## Baselines

Baseline 0 predicts the median price for the flat's town. The simplest thing that
could possibly work.

Baseline 1 looks up town and flat type together and predicts that group's median.
Still a lookup, but with a second dimension.

Baseline 2 is a linear model on the features the EDA kept: floor level, size,
remaining lease, year, flat type.

Decision: build 0 and 1 first, log both, then measure 2 against them. Beating the
better lookup by 5% or more is the pass mark. Less than that means the features
aren't earning their place, and it's better to find out before adding more of them.

## What good results look like

Baseline 2 beats the stronger lookup by at least 5%, which at [X] dollars is about
[Y] dollars of MAE. If it doesn't, the model hasn't justified itself yet and the
answer is better features, not more of them.

## Known risks

Year as a feature may extrapolate badly. If the test set contains years the model
never saw, it has nothing to place them against, and those predictions will be
wrong in a way training error won't reveal. Worth running one variant with year
and one without.

Fine-grained location may overfit. Street names run to hundreds of distinct values,
many with only a handful of sales. A linear model will fit noise in the thin ones
and dilute whatever the honest features were saying. Coarsen to town, or smooth the
encoding.

## Next steps

Build baselines 0 and 1, write their scores to experiments.csv, then run baseline 2
and compare. One row per run with the same columns every time, so comparing results
is a sort rather than a memory exercise.
