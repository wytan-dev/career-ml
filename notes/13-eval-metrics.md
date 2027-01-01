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

Ran 2026-12-30: the 2026 curve is flat at a high error and the 2025 control closes. See the section at the bottom.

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

## Duan's Smearing , ran 2027-01-01

`src/smearing_test.py` fits the frozen v8 pipeline, takes
`smear = mean(exp(residual))` on the training rows, and scores the sealed 2025-26
test twice, with expm1 alone and multiplied by that factor.

The factor is 1.00139, a 0.14% lift, not the half percent guessed above. The
residuals are in-sample, so their spread is much smaller than the out-of-sample
spread that guess was based on. A proper estimate would use out-of-fold residuals.

- 2025: bias +2,497 -> +1,592, MAE 28,739 -> 28,699.
- 2026: bias -30,425 -> -31,398, MAE 45,528 -> 46,069.
- Overall: MAE 36,972 -> 37,216, bias -13,647 -> -14,585.

2025's small positive bias closes by 905, so a slice of that year was the
transform. 2026 moves further from zero, and MAE gets worse overall, so plain
expm1 stays as the inversion and smearing is dropped.

## Done bar

This file exists, and before Tuesday I can say which number I'm trying to move first:
MAE, bias, or the worst decile.

## What the band came out as (2026-12-15)

Four folds, one per year. Each fold trains on everything before that year and scores that year
alone; the street encoder and the quarterly index are rebuilt inside the fold, so nothing sees
its own year.

| fold | year | n | MAE S$ | bias S$ | carried growth |
|---|---|---|---|---|---|
| 1 | 2023 | 25,754 | 55,648 | -51,648 | 11.8%/yr |
| 2 | 2024 | 27,832 | 31,657 | -17,580 | 8.0%/yr |
| 3 | 2025 | 25,084 | 28,821 | -23 | 5.2%/yr |
| 4 | 2026 | 24,136 | 86,879 | -84,872 | 10.7%/yr |

Mean 50,751, standard deviation 26,924, spread 58,058.

Fold 3 is the one that licenses the others. It trains on exactly what v8 trains on and returns
28,821 against production's 28,739, so the folds are measuring the same model the ladder has
been measuring all along.

36,972 is therefore one draw, not a property. That settles two open verdicts: v9's 0.4% and
v10's 3.6% both sit far inside a spread of 58k, so neither could have been resolved by a test
on this data. Reporting them as if they could was the mistake, not choosing to drop them.

The pooled 2025-26 figure of 57,291 is not a contradiction of 36,972. Fold 4 carries a different
year's growth, because it trains one year later. Same model, different anchor.

## What the spread is actually about

Bias moves with the growth rate carried into the fold year: 11.8% a year gave -51,648, 5.2% gave
-23, 10.7% gave -84,872. That could mean the estimator is noisy, so I compared each fold's
internal read against the official RPI for the year it is reading from.

| fold reads from | internal read | official RPI |
|---|---|---|
| 2021 | 11.8% | +12.7% |
| 2022 | 8.0% | +10.4% |
| 2023 | 5.2% | +4.9% |
| 2024 | 10.7% | +9.7% |

The internal reads track the official index closely enough that the carry-forward isn't
mismeasuring anything. It reproduces last year's growth faithfully and assumes it continues.
The error is the difference between last year's growth and this year's, and the official index
says that difference is large and unpredictable: 2024 was +9.7%, 2025 was +2.9%, 2026 went flat.

Stated plainly, v8 is a momentum model. It does well when the market repeats and badly when it
turns. No feature and no encoding changes that, because the growth figure is read off the
target itself.

## The next question

A 4-quarter shift means predictions are made from a price level that is already a year old, and
then extrapolated with a growth rate read from the year before that. Whether the shift can be
shortened on the scoring side, where the previous quarter's median would genuinely be known at
prediction time, is the next thing worth testing.

## Does the anchor have to be a year old? (2026-12-16)

The band said the error is momentum: v8 carries last year's growth forward. That made the
4-quarter shift look merely conservative, since a sale in quarter Q only needs Q-1's median,
which is known before Q starts. So the frozen pipeline was rerun with the shift at 4, 2 and 1.

| shift | growth window reads | read | MAE S$ | bias S$ | 2026 bias S$ |
|---|---|---|---|---|---|
| 4 | 2023 | 4.7%/yr | 36,972 | -13,647 | -30,425 |
| 2 | late 2023 into 2024 | 5.5%/yr | 38,455 | -17,897 | -36,781 |
| 1 | 2024 | 8.1%/yr | 55,008 | -45,397 | -74,008 |

Shift 4 reproducing 36,972 is what makes the other two rows readable. (The first attempt used the
3-quarter growth window from the older index version and reproduced v6 at 39,151 instead; the
control caught it before any conclusion was drawn from the sweep.)

The result is not that staleness is protective. Shortening the shift also slides the growth window
forward, because the window sits at the end of the shifted series. Shift 4 reads 2023, which was
+4.9% officially. Shift 1 reads 2024, which was +9.7%. So the sweep does not really compare stale
against fresh, it compares reading a slow year against reading a boom year, and the error follows
the year rather than the staleness.

The consequence is uncomfortable: v8's 36,972 comes from the window landing on the one slow year
in recent history. Nothing in the design selected that, and a config this fragile is worth knowing
about before it goes in a README.

## Prediction recorded before the next run

Run the same sweep inside the four CV folds. Official RPI growth for the years the windows land on:
2021 +12.7%, 2022 +10.4%, 2023 +4.9%, 2024 +9.7%, 2025 +2.9%.

- fold 2024: shift 4 reads 2022 (+10.4) against shift 1 reading 2023 (+4.9) -> shift 1 better
- fold 2025: shift 4 reads 2023 (+4.9) against shift 1 reading 2024 (+9.7) -> shift 4 better
- fold 2026: shift 4 reads 2024 (+9.7) against shift 1 reading 2025 (+2.9) -> shift 1 better

If that ordering appears, no fixed shift is right, the growth read is a coin flip on whether last
year predicts the next, and the config's accuracy is set by which year its window happens to land on.

## v13 — shift sweep, each fold on its own data (Dec 17)

Question: v11's band (28.8k–86.9k) and v12's sealed-test number for shift 1
(55,008) disagreed. Is the 4-quarter shift what makes the spread, and does
one shift hold up across folds?

Method: shift_cv.py — inside each fold, build the index from that fold's
training data only; evaluate shift 4 and shift 1 on the held-out year.
Control: shift 4 must reproduce cv_band exactly (sanity check that the new
script is wired the same way).

| fold | year | n      | shift 4 | growth | shift 1 | growth | winner |
|------|------|--------|---------|--------|---------|--------|--------|
| 1    | 2023 | 25,754 | 55,648  | 11.8%  | 26,214  | 8.1%   | 1      |
| 2    | 2024 | 27,832 | 31,657  | 8.0%   | 29,305  | 5.0%   | 1      |
| 3    | 2025 | 25,084 | 28,821  | 5.2%   | 36,090  | 9.6%   | 4      |
| 4    | 2026 | 24,136 | 86,879  | 10.7%  | 37,725  | 3.3%   | 1      |

Control: shift 4 vs cv_band, diff +0 on all four folds.

shift 4: mean 50,751   sd 26,924   [55,648, 31,657, 28,821, 86,879]
shift 1: mean 32,334   sd  5,471   [26,214, 29,305, 36,090, 37,725]

Prediction (folds 2024–2026): 3/3 held — predicted shift 1, 4, 1; got 1, 4, 1.

Result: shift 1 wins 3 of 4 folds. Mean down 36% (50,751 → 32,334), sd
down 80% (26,924 → 5,471), worst fold 37,725 vs 86,879. Only loss: 2025
(36,090 vs 28,821).

Why it flips: the shift sets two things at once — how old the price-level
anchor is, and which year's growth rate gets carried forward. Fold 2025:
shift 1 read 9.6% (2024's rate) when 2025 actually grew 2.9% — lost.
Fold 2026: shift 4 read 10.7% (2024's rate), shift 1 read 3.3% — shift 1
won by 49k. So the winner follows whichever year's growth the window lands
on; the growth read is a coin flip on whether last year predicts next.

The tell is fold 2024: shift 1 read 5.0% (2023's rate) while 2024 grew
9.7% — the worse growth number — and still won by 2,352. Shift 4
extrapolates from a level five quarters old, shift 1 from one quarter old,
and in 2024 the fresher anchor did the work.

Open questions:
- The fold table dropped bias. Whether fold 2024's win came from a better
  level or a tighter spread is not settled.
- v12 scored shift 1 at 55,008 on the sealed 2025-26 test, here it averages
  32,334. Not a contradiction: the folds retrain each year (index ends the
  year before), the test used one index built from data ending 2024, so its
  shift 1 read 2024's 9.7% into both 2025 and 2026.

Verdict: no fixed shift is robust — the ordering follows the year. Shift 1
is the better default when retraining each year.


## v13b — bias beside MAE: the shift-1 win is a level win (2026-12-19)

Print-only change to src/shift_cv.py: the fold table now carries signed bias next to
MAE for both shifts. Control: shift 4 reproduces cv_band to the dollar (diff +0 on
all four folds).

| fold | year | n      | shift 4 MAE | shift 4 bias | shift 1 MAE | shift 1 bias | winner |
|------|------|--------|-------------|--------------|-------------|--------------|--------|
| 1    | 2023 | 25,754 | 55,648      | -51,648      | 26,214      | -8,087       | 1      |
| 2    | 2024 | 27,832 | 31,657      | -17,580      | 29,305      | +13,239      | 1      |
| 3    | 2025 | 25,084 | 28,821      | -23          | 36,090      | -24,028      | 4      |
| 4    | 2026 | 24,136 | 86,879      | -84,872      | 37,725      | -22,715      | 1      |

spread = sqrt(MAE^2 - bias^2), in S$:

| fold | year | spread shift 4 | spread shift 1 |
|------|------|----------------|----------------|
| 1    | 2023 | 20,717         | 24,935         |
| 2    | 2024 | 26,327         | 26,144         |
| 3    | 2025 | 28,821         | 26,928         |
| 4    | 2026 | 18,566         | 30,120         |

Read: the shift-1 win is a bias win, not a scatter win. Fold 2024 — the tell —
bias goes -17,580 to +13,239, shrank 4,341 and crossed zero, while the spreads are
26,327 vs 26,144 (183 apart). Of the 143.4M drop in MAE^2, 133.8M (93%) is bias and
9.6M is spread. Same across the table: shift 1's spread is no better (24.9k / 26.1k
/ 26.9k / 30.1k against 20.7k / 26.3k / 28.8k / 18.6k), yet it wins three folds
because the bias falls 43.6k, 4.3k and 62.2k there. The one loss, 2025, is also
bias: -24,028 against -23.

So the shift does not make predictions tighter; it moves where they sit. A fresher
anchor is a better level most years, and worst at the turning year when the latest
growth read stops repeating (2025: read 9.6%, actual 2.9%).

Call: shift 1 becomes the default — on the condition the index is rebuilt each year
from the rows available at that point, as every fold here does. The edge is the
fresher level; freeze the index and the freshness is gone. Keep shift 4 as the
fallback, and report both.


## v13c — the sample's own median tracks the RPI (2026-12-19)

The probe left over from the shift thread: does the sample's quarterly median log price move with
log(RPI)? src/median_vs_rpi.py, 246,202 post-2017 rows, quarterly median resale_price (log1p),
RPI from data/rpi_quarterly.csv (1990Q1-2026Q3). Both series set to 0 at 2019Q1, gap = log_med
minus log_rpi, year-on-year = diff(4). Figure: notebooks/fig_median_vs_rpi.png.

- gap: peaks at 0.081 in 2021Q2, then 0.019-0.032 through 2023-2024, 0.015-0.027 through 2025,
  0.024 / 0.027 / 0.041 in 2026 Q1-Q3.
- year-on-year: 2024 nearly identical (2024Q4: 0.094 against 0.093); 2025 close (2025Q4: 0.016
  against 0.028).
- one break: 2026Q3, sample +1.3% on the year against the RPI at -0.6%.

Read: the two track, so the 2026 gap is index vintage, not a change in the mix of flats sold.
The 2026Q3 point is one quarter and is the RPI figure most likely to be revised; record it,
do not chase it. The time-term thread is closed: no time encoding fixes the 2026 miss, because
the 2026 slowdown was not in the data before 2026. That is an information limit; report per year.

Limits: the sample median is not composition adjusted (the RPI is hedonic), so a shift in the mix
of flats would show up in the median as price growth; RPI quarters are also revised later.


## Why fold 4 moves between runs (2026-12-29)

- On the same machine, fold 4 early-stopped at 3,997 iterations and scored S$86,879; another run stopped at 3,519 and scored S$87,310 (four-fold mean 50,859, sd 27,117 against 50,751 / 26,924).
- Parallel histogram building sums floats in the order threads finish, so thread count or scheduling changes rounding, nudges split gains, and can move early stopping to a different iteration.
- The four dials: `deterministic` (CPU-only request for stable results across `num_threads`), `num_threads` (thread count, 0 = OpenMP default, not to be changed mid-training), `force_col_wise` / `force_row_wise` (fix histogram direction, mutually exclusive; both false lets LightGBM time both and pick one), and `random_state` (seeds bagging and `feature_fraction`, but is overridden by explicit seeds).
- The docs say pin it with `deterministic=true` plus one of `force_col_wise=true` or `force_row_wise=true` (never both), on the condition of the CPU device and the same data and parameters, with `num_threads` allowed to differ.
- Caveat: `deterministic=true` may slow training, and results are still expected to differ with different seeds, LightGBM versions, compiler builds, or systems.

## v13e — the loader picked v6; corrected 4q pinned rerun (2026-12-29)

`cv_band.py` and `shift_cv.py` both load the frozen config by scanning `src/` for the
first module exposing all seven names. `index_4q.py` exposes only `build_index` at
module level, with the rest on its `v6` module, so `time_index.py` wins. That is the v6
script with a 3-quarter growth window (`tail(3)`). Fold 3 was the tell: 28,821 with bias
-23 is v6's 2025 row, while v8's 2025 row is 28,739 with bias +2,497. v12 was not
affected because `shift_sweep.py` carries its own `tail(4)` index.

The corrected pinned rerun loads `index_4q.py` explicitly, uses the 4-quarter window
for both shifts, and sets `deterministic=true` plus `force_col_wise=true`. Two runs
repeated exactly, including fold 4 at 3,519 iterations.

| fold | year | n | shift 4 MAE / bias / growth / iters | shift 1 MAE / bias / growth | winner |
|---|---|---|---|---|---|
| 1 | 2023 | 25,754 | 53,102 / -48,693 / 11.1% / 324 | 26,708 / -9,841 / 8.6% | 1 |
| 2 | 2024 | 27,832 | 30,104 / -13,244 / 7.0% / 2964 | 29,727 / +14,331 / 4.7% | 1 |
| 3 | 2025 | 25,084 | 28,739 / +2,497 / 4.7% / 3995 | 32,739 / -17,868 / 8.1% | 4 |
| 4 | 2026 | 24,136 | 83,471 / -81,219 / 9.8% / 3519 | 42,057 / -30,221 / 5.0% | 1 |

shift 4: mean 48,854   sd 25,642   [53,102, 30,104, 28,739, 83,471]
shift 1: mean 32,808   sd  6,640   [26,708, 29,727, 32,739, 42,057]

Control: fold 3 shift 4 matches v8's 2025 row to the dollar (28,739, bias +2,497).
The old band (50,751 / 26,924) and old shift-1 fold results came from the v6 3-quarter
window and must not be quoted as v8. Direction holds: shift 1 wins 3 of 4 folds and
cuts sd; 2025 is still its only loss (32,739 against 28,739).


## The learning curve, run at last (2026-12-30)

Decision 2's pre-registered test, run on the pinned 4q config: fold 4 (2026) with fold 3 (2025) as the control. Both 100% rows reproduce the band to the dollar — 2025 at 28,739 with 3,995 iterations, and 2026 at 83,471 with 3,519.

| year | share of training rows | n_train | train MAE S$ | validation MAE S$ | p90 S$ | worst-decile mean S$ |
|---|---:|---:|---:|---:|---:|---:|
| 2026 | 25% | 55,516 | 21,335 | 83,637 | 151,164 | 192,996 |
| 2026 | 50% | 111,033 | 21,165 | 78,923 | 143,229 | 182,203 |
| 2026 | 75% | 166,550 | 21,166 | 85,009 | 150,904 | 188,668 |
| 2026 | 100% | 222,066 | 20,657 | 83,471 | 147,630 | 185,816 |
| 2025 | 25% | 49,246 | 21,709 | 32,690 | 73,154 | 106,746 |
| 2025 | 50% | 98,491 | 20,352 | 30,237 | 66,097 | 98,471 |
| 2025 | 75% | 147,736 | 20,343 | 29,461 | 64,222 | 93,484 |
| 2025 | 100% | 196,982 | 19,743 | 28,739 | 62,916 | 94,571 |

The 2026 curve is flat at a high error (train near 21,000, validation near 83,000 at every size), which is the mis-specification shape and means more data will not help. The 2025 control falls from 32,690 to 28,739 as the rows grow, which is the variance shape and means more data helps, slowly.

On the 2026 fold the MAE is 83,471, the 90th percentile is 147,630 and the worst tenth averages 185,816, so the single-flat answer is "expect around 83,000, and a tenth of cases are off by more than twice that".

The subsample is random inside the fold's own training rows, so this measures data volume and says nothing about a different era. The prediction recorded on 14 December held.
