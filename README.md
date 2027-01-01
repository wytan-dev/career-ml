# career-ml

This project predicts the resale price of an HDB flat in Singapore: the price a
second-hand public-housing flat (built by Singapore's Housing & Development Board)
sold for. It learns from public records of past flat sales on data.gov.sg.

The model looks at a flat's features (such as its town, flat type, floor area, floor
level and remaining lease) plus a time trend. It combines a linear regression (a
weighted sum of those features) with a second model that learns to correct the
linear model's remaining mistakes.

The current model (v8) is off by S$36,972 on average on the held-out 2025–26 test
set, which is 5.6% of the average sale price in that test set (S$660,337). This is
one measurement, not a fixed property: when the same model is retrained four times
and tested on a different year each time (2023–2026), its average error ranges from
S$28,739 to S$83,471 (mean S$48,854, standard deviation S$25,642).

## The question

- What is predicted: `resale_price`, the sale price in Singapore dollars. Prices
  vary a lot, so the model learns the log of the price (`log1p(resale_price)`) and
  converts predictions back to dollars (`expm1`) before scoring them.
- Train/test split: sales are split by date, not at random. Sales before 2025 are
  the training set (196,982 rows), used to teach the model. Sales in 2025 and 2026 are
  the test set (49,220 rows), held out so the score measures predicting future sales
  rather than remembering the past.
- Metric: the headline score is mean absolute error (MAE) in S$: the average dollar
  gap between the predicted price and the actual price. Lower is better. A second
  score, RMSE on the log scale, is reported alongside it to compare models; it is not
  in dollars.
- Result: see [the ladder](#the-ladder) below for how v8's S$36,972 compares with
  earlier versions and the basis each score was measured on.

## The data

The source is data.gov.sg, the Singapore government's open-data portal. The dataset is
HDB's [Resale flat prices based on registration date from Jan-2017 onwards](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view).
One row is one completed resale: the month, town, block, street, flat type, flat model,
floor area, storey range, lease start, remaining lease, and the resale price in S$.

The numbers in this README come from the processed file
`notebooks/data/processed/hdb_clean.parquet`: 246,202 rows and 17 columns (11 from
the CSV plus 6 derived), covering January 2017 to December 2026. The current CSV
download has the same 246,202 rows; `notes/01`'s 245,973 rows came from an older
download of the same dataset.

The notebook (`notebooks/hdb_dataset.ipynb`) makes these cleaning and feature calls:

- `month` is parsed from text into a date, and `year` is extracted from it, so sales
  can be ordered in time for the chronological split and the time trend.
- `flat_age` is the sale year minus `lease_commence_date`: how old the flat was at sale.
- `storey_mid` turns the storey-range text (e.g. "04 TO 06") into one number (the
  midpoint, 5) so floor height can be used as a feature.
- `remaining_lease_years` turns text like "61 years 04 months" into 61.33 years.
- A winsorized copy, `resale_price_w`, caps price at the 1st and 99th percentiles
  (S$235,000 to S$1,120,000) so charts are not stretched by extreme sales. The raw
  `resale_price` stays beside it, and models train on the raw column because that is
  the real price we are trying to predict.
- `flat_age` is left out of the models because it is almost the inverse of
  `remaining_lease_years` (correlation -1.00), so it adds no new information.
- The 12 jumbo flats above 200 sqm (up to 366.7 sqm) are kept and flagged with
  `is_jumbo = 1`, so they remain in the data without looking like data-entry errors.

No rows are dropped: the CSV and the parquet both have 246,202 rows.

## The ladder

Each row is a baseline or model version; each change is measured against the row above
it. The basis column says where the score came from, and scores on different bases
are not directly comparable.

| version | change | MAE S$ | basis | decision |
|---|---|---:|---|---|
| B0 | constant median | 211,861 | sealed test 2025–26 | baseline floor to beat |
| B1 | town × flat_type lookup | 172,816 | sealed test 2025–26 | beats B0 by 18.4%, but 97% is stale-level bias |
| B1r | recency lookup, best 3-month window | 83,191 | sealed test 2025–26 | fair bar for linear; window was picked on test |
| v1 | log target + year; 4 numeric + one-hot town, flat_type | 54,699 | sealed test 2025–26 | first real model; year sets the level |
| v2 | + log_area, flat_model, lease_commence_date | 52,618 | sealed test 2025–26 | accept, +3.8% vs v1 |
| v3 | + out-of-fold smoothed street target encoding (k=15) | 51,255 | sealed test 2025–26 | keep for trees only; +2.6%, but 20.9% train–test gap |
| v4 | street encoding centred on town encoding | 51,253 | sealed test 2025–26 | drop; same as v3, the S$2 gap is noise |
| v5a | naive LightGBM with year as a feature | 80,936 | sealed test 2025–26 | reject; trees cannot extrapolate the year trend |
| v5b | linear(year) + LightGBM on residuals (linear alone 50,968) | 39,952 | sealed test 2025–26 | keep street_te; fix the time term next |
| v6 | carry-forward quarterly price index, 3-quarter growth | 39,151 | sealed test 2025–26 | 2026 bias is an information limit |
| v7 | 4-quarter index on 2024 holdout (8q 44,956; 12q 45,597) | 44,903 | 2024 holdout | keep 4-quarter window; stop tuning time |
| v8 | 4-quarter growth window instead of 3-quarter | 36,972 | sealed test 2025–26 | promoted to production |
| v9 | street × flat_type encoding (k=15, min 30) | 36,810 | sealed test 2025–26 | drop; 0.4% is inside noise |
| v10 | published HDB price index as time term, lag 1 quarter | 35,626 | sealed test 2025–26 | diagnostic only; tighter but worse level |
| v11 | expanding-window CV on frozen v8, folds 2023–26 | 48,854 (sd 25,642) | four-fold mean | report a band, not one number |
| v12 | shift sweep on test: 4 / 2 / 1 quarters | 36,972 / 38,455 / 55,008 | sealed test 2025–26 | no fixed shift chosen |
| v13 | 4-fold retrained shift sweep: shift 4 / shift 1 | 48,854 / 32,808 | four-fold mean | shift 1 default if index rebuilt yearly; shift 4 fallback |

Read down the version column: each change is compared with the row directly above it,
and the basis column says whether that comparison was on the sealed 2025–26 test, the
2024 holdout, or a four-fold mean. Read that way, the later gains — v9's 0.4%, v10's
3.6% and v13's shift-1 mean of S$32,808 — all sit inside the four-fold band of
S$28,739–S$83,471.

A few terms from the table, in plain words: a "lookup" predicts from past sales with
the same town or flat type; "one-hot" means separate yes/no flags for each category;
"target encoding" replaces a category (like a street) with a smoothed average price
learned from training data only; "out-of-fold" means a row's own sale is never used in
its encoding; "LightGBM" is a gradient-boosted tree model; "CV" is cross-validation;
and "shift" is how many quarters back the price index starts.

## The time term, and what it settled

First, a definition used from here on. Bias is the average signed error: actual price
minus predicted price. Positive bias means the model guessed too low; negative bias
means it guessed too high (it "paid too much").

The first linear model (v1) included the year and scored MAE S$54,699 on the 2025–26
test. Remove the year and the same model jumps to S$175,591. Year is not one feature
among many; it sets the price level the whole prediction sits on.

A single straight-line year term ("price rises by the same slope every year") did not
hold. On a 2024 holdout it scored S$53,288 with bias +S$35,150 (guessing too low),
while the 4-quarter index scored S$44,903 with bias +S$836. On 2025–26 the same linear
year term overshot the other way: in the v5b residual model the 2026 bias was
-S$37,477. One straight slope could not follow a price path that curved.

Trees did not solve it. A naive LightGBM with year as a feature scored S$80,936 on the
test set. A tree can only predict levels it saw in training, and the last year it saw
was 2024, so every 2025–26 prediction was clamped near the 2024 level (MAE S$78,967 in
2025 and S$82,983 in 2026).

What worked was a carry-forward quarterly index. Record the typical (median) sale
price in each quarter from training data only, start from the level four quarters back
so a sale never uses its own quarter, and extend the latest level into future quarters
at the recent growth rate. The 4-quarter version (v8) scored S$36,972, but the 2026
bias stayed large at -S$30,425 (v6 had -S$37,615), meaning the model still guessed
about S$30,425 too high in 2026. The slowdown began after the training data ended, so
the index carried a growth rate that was true in training but not in 2026.

An outside number did not close it either. HDB publishes a quarterly Resale Price
Index (RPI). Using that published index, lagged one quarter so only an already
published value is used, scored S$35,626 (v10) against S$36,972. The 2026 bias
improved to -S$20,968, but the 2025 bias swung from +S$2,497 to -S$17,816. It bought
2026 and paid for 2025. That made it a diagnostic, not a replacement model.

The 2026 miss is therefore an information limit: the clue was not in the data available
before 2026. No time encoding closes it, so report MAE and bias by year.

## What was tried and dropped

- v4, centred street encoding. A street encoding gives each street a smoothed price
  adjustment learned from past sales. Centring it on its town was meant to isolate
  "this street versus its town", but the model already has a per-town switch that can
  absorb any town-wide offset, so the two versions predict the same numbers. Its
  S$51,253 against v3's S$51,255 is a S$2 optimiser difference, not signal.

- v9, street × flat_type key. A lookup for each street and flat-type pair, falling
  back to street then town when a pair has too few sales. It scored S$36,810 against
  v8's S$36,972: a 0.4% gain, inside the noise. It also traded bias between years
  (2025 got S$2,850 worse while 2026 got S$4,673 better), and the residual tree already
  gets both street and flat type and can learn that interaction itself.

- v10, published HDB Resale Price Index as the time term. A real external index
  improved 2026 (bias -S$20,968 against v8's -S$30,425) but hurt 2025 (bias -S$17,816
  against +S$2,497), so overall MAE only moved from S$36,972 to S$35,626. It made
  predictions tighter but landed at a worse level. Kept as a diagnostic, not promoted.

- v12, shift sweep on the sealed test. The shift is how many quarters back the price
  anchor starts. Shifting by 4, 2 and 1 quarters scored S$36,972 / S$38,455 / S$55,008.
  Shift 4 reproduced v8; shorter shifts also slide the growth window onto a different
  year, so the sweep compared which year's growth was read, not just how old the
  anchor was. No fixed shift was chosen; the question went to four-fold validation.

- The lease hypothesis. The guess was that cheap flats with large misses were
  short-lease flats. The worst over-predicted cases (Depot Road and Klang Lane) had 75
  to 78 years of lease left, so lease decay was not causing the miss. Dropped.

Keeping this rejected list is deliberate: it records what was tested and why it failed,
so the same ideas are not rerun by mistake.

## Validation

The production score of S$36,972 is one test split, so the model was checked with four
folds. A fold trains on all sales before one year and scores only that year. The window
expands as the year moves forward, so each fold trains on everything before it. All
folds reuse the frozen v8 configuration and rebuild the street encoding and the
quarterly index inside the fold from its training rows only.

| fold | year scored | MAE S$ | bias S$ | growth carried forward |
|---|---|---:|---:|---:|
| 1 | 2023 | 53,102 | -48,693 | 11.1%/yr |
| 2 | 2024 | 30,104 | -13,244 | 7.0%/yr |
| 3 | 2025 | 28,739 | +2,497 | 4.7%/yr |
| 4 | 2026 | 83,471 | -81,219 | 9.8%/yr |

The four-fold mean MAE is S$48,854 with standard deviation S$25,642, ranging from
S$28,739 to S$83,471. The bias follows the growth rate each fold carried: 11.1% a year
into 2023 gave bias -S$48,693; 4.7% into 2025 gave +S$2,497; 9.8% into 2026 gave
-S$81,219. Fold 3 is the control: it trains on the same rows as the production model
and matches its 2025 row to the dollar (S$28,739, bias +S$2,497). `src/cv_band_deterministic.py`
loads the 4-quarter configuration explicitly and sets `deterministic=true` with
`force_col_wise=true`; two runs repeated fold 4 exactly at 3,519 iterations and
S$83,471. The older `cv_band.py` scan picked the 3-quarter v6 config, so its band
(S$50,751 / S$26,924) should not be quoted as v8.

v13 retrained all four folds with shift 1 instead of shift 4:

| model | four-fold mean MAE S$ | standard deviation S$ | worst fold S$ |
|---|---:|---:|---:|
| shift 4 (v8 configuration) | 48,854 | 25,642 | 83,471 (2026) |
| shift 1 | 32,808 | 6,640 | 42,057 (2026) |

Shift 1 wins three of four folds and cuts the 2026 fold from S$83,471 to S$42,057; its
only loss is 2025 (S$32,739 against S$28,739). The gain is a better overall price level,
not a tighter spread. It holds only if the index is rebuilt each year from the rows
available at that point, as these folds do. With a frozen index, shift 4 stays as the
fallback. Report both.

## What I would do next

The 2026 gap is an information limit, so I would not add any new encodings. I would
make the next attempt on the data side: find an input that existed before 2026 and
moved with the slowdown, or accept the error and report it by year.

Either way, I would report a prediction interval (a low-to-high range that says where
the actual sale is likely to fall) instead of a single dollar number, so the reader
sees how much the answer depends on the year's market.

On the engineering side, I would move to shift 1 once the index is rebuilt each year
from the rows available at that point, keeping shift 4 as the fallback when the index
is frozen. No new encodings until one of those changes the picture.

## How to reproduce

You need Python 3.11 or newer and uv installed.

1. Clone the repository and enter it:

   ```bash
   git clone https://github.com/wytan-dev/career-ml.git
   cd career-ml
   ```

2. Create the environment and install the dependencies:

   ```bash
   uv sync
   ```

3. Get the data. On the data.gov.sg page for
   [Resale flat prices based on registration date from Jan-2017 onwards](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view),
   download the CSV and save it as
   `data/Resale flat prices based on registration date from Jan-2017 onwards.csv`.
   The published file is updated daily; the scores here come from the 246,202-row
   copy covering January 2017 to December 2026.

4. Build the cleaned parquet. The notebook reads `../data/...` and writes
   `data/processed/hdb_clean.parquet` relative to `notebooks/`, so it must run with
   `notebooks/` as its working directory. Jupyter is not in `pyproject.toml`; start
   it with uv from the notebook folder:

   ```bash
   cd notebooks
   uv run --with jupyter jupyter lab
   ```

   Run all cells in `hdb_dataset.ipynb`; it writes
   `notebooks/data/processed/hdb_clean.parquet` (and updates the notebook's saved
   cell outputs, so the tracked notebook may show as modified). Alternatively, open
   the `notebooks/` folder as the workspace in VS Code with the uv environment, so
   the notebook's working directory is `notebooks/`.

5. From the repository root, run the scripts that produce the headline and the band.
   If you are still in `notebooks/` from step 4, go up one level (`cd ..`) first.
   Prefix with `uv run` as shown (or activate `.venv` and use `python` directly):

   ```bash
   uv run python src/index_4q.py   # prints v8: S$36,972 on the 2025-26 test
   uv run python src/cv_band_deterministic.py  # prints the four-fold band: mean S$48,854
   ```

   Running these scripts appends rows to `experiments.csv` (that is what `log_row`
   does by design), so a fresh run leaves that tracked file modified.

### Optional: published-index check (v10)

The optional published-index check needs `data/rpi_quarterly.csv`, downloaded from
the data.gov.sg
[HDB Resale Price Index](https://data.gov.sg/datasets/d_14f63e595975691e7c24a27ae4c07c79/view)
page and saved with header `quarter,index`. Then run
`uv run python src/exog_index.py`.


### Optional: Capacity sweep
  The residual tree's two capacity settings, `num_leaves` and
  `min_child_samples`, were moved around the frozen values of 63 and 40, and each
  setting was scored on fold 2025 and fold 2026 on its own against controls of
  S$28,739 and S$83,471. No setting beat the control on both folds. Halving the
  leaves and coarsening them (80 samples per leaf) lost on both years. With 127
  leaves 2026 improved from S$83,471 to S$82,909 while 2025 slipped from S$28,739
  to S$28,866; with 20 samples per leaf 2025 improved to S$28,507 while 2026 slipped
  to S$83,956. The largest move is 0.7%, and the 2026 bias barely moved, so the
  frozen defaults stay. `src/capacity_sweep.py`.
