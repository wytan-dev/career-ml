# Evaluation, done properly

## Decision 1: report a band, not a single number

The same model already scored 28,739 on 2025 and 45,528 on 2026. The 36,972 we
quote is the midpoint of two regimes, so it describes neither of them.

Plan: `TimeSeriesSplit`, expanding window, 5 folds, each validation block six months
long and ending at 2022-12, 2023-06, 2023-12, 2024-06 and 2024-12. Report MAE per
fold, then mean and standard deviation across folds. The 2025-26 test set stays
sealed throughout.

Expanding rather than rolling because a rolling window throws away 2017-2019, which
is the only pre-surge regime in the data and the only thing that lets the model see a
different market from the one it's scored on.

Cost: five fits instead of one, and the CV scores will sit above the test score
because those years are harder. That's fine, the band is the point.

## Decision 2: write down the learning-curve reading before running it

A learning curve plots error against training set size. Two shapes matter.

If the training and validation curves converge at a high error, the model is
mis-specified and more data won't help.

If a gap stays open and closes slowly as data grows, the problem is variance and more
data will help.

Prediction, recorded now: the 2026 error should show the first shape, because the
regime in that year doesn't exist anywhere in training. Writing this down first is
what stops me reading the plot backwards once I've seen it.

## Decision 3: MAE on its own hides the tail

Report three things: MAE in S$, the mean absolute error of the worst decile, and the
90th percentile of absolute error.

Reason: MAE is a mean over a skewed distribution, so ten percent of sales can be off
by three times that number and the headline never moves. Someone deciding whether to
trust the model needs to know what the bad cases cost.

Also worth holding: MAE minimises the median, RMSE minimises the mean, so the two
will disagree about which model is better whenever errors are skewed. Our `expm1`
predictions are medians, which is one reason the level sits low.

## CV design

- Expanding window, 5 folds, six-month validation blocks ending 2022-12 through
  2024-12.
- One-quarter gap between the end of training and the start of validation, because
  the street encoding draws on prices from those months.
- The street encoder is rebuilt inside each fold, on that fold's training rows only.
  No full-frame encoding, ever.
- Each fold reports n, pooled MAE, MAE by year, and bias by year. Across folds, the
  mean and standard deviation of MAE.
- 2025-26 is never scored during CV.

## Next experiment: Duan's smearing

Fitting on log(price) and predicting with `expm1` gives a conditional median, not a
mean, so the level sits low by roughly `exp(sigma^2 / 2) - 1`. With RMSE(log) near
0.1 that's about 0.5%, or 3k on a 550k flat, in every version so far including v8.

Test: multiply predictions by the mean of `exp(residuals)` measured on training rows,
then re-check per-year bias. If 2025 moves toward zero, part of what looked like a
regime effect was the transform all along.

## Done bar

This file exists, and before Tuesday I can say which number I'm trying to move first:
MAE, bias, or the worst decile.
