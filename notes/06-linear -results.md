# Linear model on log price — first result (2026-12-05)

MAE S$54,699 (8.3% of mean price), RMSE(log) 0.1067, bias −1.2%.
Beats the recency lookup bar (S$83,191) by 34%.
Dropping `year` → MAE S$175,591: time sets the level, it is not one feature among six.

## Error anatomy

**Big flats are systematically under-priced.** Mean error by flat type:
MULTI-GENERATION +45,851, EXECUTIVE +13,046, 4 ROOM +10,278, 5 ROOM +7,112,
3 ROOM +2,911, 1 ROOM −2,437 (positive = actual above prediction).
A straight-line size effect cannot express that large units rise faster than
proportionally. Fix candidate: `log(floor_area)`, and a size × flat_type interaction.

**Worst under-predictions: structurally unusual units.** Kallang 3 ROOM 93.8 sqm
at S$1.108M vs S$541k predicted (jumbo-converted 3-room); Bukit Merah 4 ROOM
150 sqm at S$1.53M vs S$991k. `(town, flat_type)` does not identify a property;
area is doing that work, and linearly.

**Worst over-predictions: the biggest units.** Bishan Maisonette 187 sqm: predicted
S$1.84M vs S$1.35M actual (S$491k too high). Same root cause — a linear size term
overshoots at the top of the range.

**Lease hypothesis rejected.** The over-predicted cheap flats (Depot Rd, Klang Lane)
have 75–78 years remaining, so lease decay is not the driver. Recorded and discarded.

**Town is too coarse.** Within-town, within-4-ROOM street price-per-sqm spans
2.0–2.7× (Bedok 2.67×, Queenstown 2.61×, Toa Payoh 2.47×). The uncontrolled
street-median spread was 2.5–3.8×, but that includes flat-type mix; the controlled
figure is the one to quote. `town` is a 26-level stand-in for a ~600-level reality.

## Validation and a caveat (added after rerun)

**One-year extrapolation holds.** Fit on data <2024, scored on 2024: MAE S$55,252
vs S$54,699 on the 2025-26 test set. The `year` term generalises outside the
training window rather than fitting this particular split.

**The linear trend is too steep at the far end.** Residual means flip sign:
2025 +25,291 (under-predicting), 2026 −10,118 (over-predicting). MAE by year
53,115 / 56,345. Pooled bias (−1.2%) hides two opposite errors cancelling.
Interpretation: prices flattened during 2026 while the straight-line year term
kept climbing. Consequence: the model over-values recent sales by ~S$10k.
Next: per-year evaluation as standard; consider a price-index feature or a
piecewise/curvature term instead of a single linear slope.


## Next features (Monday)

1. `log(floor_area)` — fixes the maisonette/jumbo overshoot
2. `flat_model` — one-hot; era + layout that size misses
3. `lease_commence_date` — building generation
4. smoothed, out-of-fold street target encoding (train-only; k≈15 prior toward town mean)
