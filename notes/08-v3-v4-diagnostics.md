# Diagnostics: street encoding, collinearity, and where the linear model tops out
(2026-12-06)

## What was run

| variant | MAE S$ | against v2 |
|---|---|---|
| v2 baseline (no street) | 52,618 | |
| v3 street target encoding, out-of-fold, k=15 | 51,255 | 2.6% better, in-sample/test gap 20.9% |
| v4 street centred on town | 51,253 | no change |
| lease audit, both lease columns | 52,618 | |
| lease audit, remaining lease only | 52,214 | 0.8% better |

## 1. The lease columns are near-collinear, not exactly collinear

I claimed an exact identity first. The data refused it.

Correlations: remaining lease against lease_commence_date is +0.987, against year
it is -0.026. The expression `remaining + commence - year` has mean 49.9 and
standard deviation 28.1, so it is not constant.

That matters because exact collinearity would leave MAE untouched when you drop a
column, and MAE moved 404 when I did. So the pair was only near-collinear. The
coefficients are unstable and the credit splits arbitrarily between them (-0.319
against +0.460, cancelling), but the predictions themselves hold up.

The lesson is the reverse of the tidy one: removal can still help when the algebra
looks neutral, because near-collinearity inflates coefficient variance.

## 2. Remaining lease was computed at dataset build time, not at sale

A 2017 sale and a 2024 sale from the same block carry the same value. That is mild
look-ahead, and worse, it removes any ability to explain how prices moved over
time. It is also why the column sits so close to lease_commence_date, since both
are essentially "the block's vintage" dressed differently.

## 3. Centring a child encoding on its parent is algebraically null

town is a one-hot dummy, and a dummy absorbs any per-town constant, so street_te
and street_dev produce the same fit. The two dollars between 51,255 and 51,253 is
optimiser path, not signal.

Centring only starts to matter when the parent is absent from the model, or when
regularisation is doing something with the scale.

## 4. One linear street term cannot say "cheap for its town and its flat type"

That is a multiplicative statement, and this model is additive. The street term
moved predictions by 2 to 3% because it competes with a strong town dummy. The
2.0 to 2.7 times within-town spread is real, but it is not reachable this way.

## 5. Trees cannot extrapolate

A tree reports the average of the nearest bin it saw, so every row past 2024 lands
on the 2024 level. Feed year to a GBM naively and it will score around S$78k,
worse than 51,253, for structural reasons rather than tuning ones.

## Decisions

- Drop lease_commence_date, keep remaining_lease_years and year. v5 expected near
  S$50.8k.
- One more variant on the linear model, then stop feature engineering on it.
- Monday: the residual model. Linear handles year, the GBM learns what's left.
- Add street x flat_type as a composite key, encoded out-of-fold with smoothing.

## Gaps to re-test

- Why "no new information" applies to dropping lease_commence_date: it's a linear
  transform of a column already present.
- Leakage: an encoding computed before the train/test split, and what the inflated
  score hides.
- Near versus exact collinearity, which one leaves predictions unchanged and why.
- remaining_lease + commence - year is not constant in this file, and what that
  reveals about how the column was built.
