# Linear model on log price, first result (2026-12-05)

MAE S$54,699, about 8.3% of the mean sale price. RMSE(log) 0.1067, mean error
-1.2% of price. Against the recency lookup bar of S$83,191 that is 34% better,
and it is the first number in this project worth calling a model.

Dropping year sends MAE to S$175,591. Time sets the level here. It is not one
feature among six.

## Where the error sits

Big flats come out systematically under-priced. Mean error by flat type, with
positive meaning the actual price came in above the prediction:

| flat type | mean error |
|---|---|
| MULTI-GENERATION | +45,851 |
| EXECUTIVE | +13,046 |
| 4 ROOM | +10,278 |
| 5 ROOM | +7,112 |
| 3 ROOM | +2,911 |
| 1 ROOM | -2,437 |

The pattern runs monotonically with size, which points at the size term itself.
A straight line in square metres cannot express that large units get more
expensive faster than proportionally. Two candidates: log(floor_area), and a
size x flat_type interaction.

The worst under-predictions are structurally odd units. A Kallang 3 ROOM of
93.8 sqm sold for S$1.108M against S$541k predicted, and a Bukit Merah 4 ROOM of
150 sqm sold for S$1.53M against S$991k. These are jumbo conversions, and they
show that (town, flat_type) does not identify a property. Area is carrying that,
and carrying it linearly.

The worst over-predictions are the largest units: a Bishan maisonette at 187 sqm
was predicted at S$1.84M against S$1.35M actual, S$491k too high. Same cause from
the other end. A linear size term overshoots at the top just as it undershoots in
the middle.

Lease decay is not the explanation. The over-predicted cheap flats on Depot Road
and Klang Lane have 75 to 78 years remaining, so age is not driving it.
Hypothesis recorded, then dropped.

Town is too coarse a location variable. Among 4 ROOM flats only, within a single
town, price per square metre still varies 2.0 to 2.7 times from street to street
(Bedok 2.67, Queenstown 2.61, Toa Payoh 2.47). The uncontrolled street spread,
which mixes flat types together, was 2.5 to 3.8 times, but the controlled figure
is the one to quote. Twenty-six towns are standing in for something closer to six
hundred streets.

## Validation, added after a rerun

The year term survives one year out. Fitting on data before 2024 and scoring 2024
gives S$55,252 against S$54,699 on the real test set, so the term generalises
rather than fitting one split.

The slope is too steep at the far end though. Residual means reverse sign between
the two test years: +25,291 in 2025 (under-predicting) and -10,118 in 2026
(over-predicting). MAE by year is 53,115 and 56,345.

The flip is the interesting part. A pooled bias of -1.2% is two opposite errors
cancelling each other out. The reading: 2025 sales ran above the fitted line, then
prices flattened through 2026 while the line kept climbing. Either way the model
over-values recent sales by roughly S$10k, and one pooled number was never going
to show that.

Two habits come out of this. Per-year evaluation becomes standard rather than
optional. And the time term wants a price index or a curve, not a single slope.

## Next features, Monday

1. log(floor_area), to fix the maisonette and jumbo overshoot
2. flat_model one-hot, which carries era and layout that size misses
3. lease_commence_date, as a building-generation signal
4. smoothed out-of-fold street target encoding, k of about 15, fitted on training
   folds only
