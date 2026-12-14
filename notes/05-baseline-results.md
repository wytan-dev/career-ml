# Baseline results

## Time drift dominates the error (2026-12-05)

The two lookups scored MAE S$211,861 (B0, town median) and S$172,816 (B1, town
and flat type together). That's an 18.4% improvement, which looks like progress
until you look at the level rather than the ranking.

| | MAE S$ | mean prediction |
|---|---|---|
| B0 town median | 211,861 | |
| B1 town x flat type | 172,816 | 492,040 |
| actual sales | | 660,337 |

The average test sale went for S$660,337. The average B1 prediction was
S$492,040. Every prediction sits about S$168,000 too low, which is 25.5% of the
sale price.

That single bias accounts for 97% of B1's error. Remove the level error and
around S$39,000 of MAE remains. So B1 isn't bad at telling flats apart, it's
stuck at a price level from the middle of its training history: the median it
looks up is computed across 2017-2024, and the market kept climbing after that.

Three consequences.

Year has to be a feature. Without it the model has no way to express where in
time a sale sits, and no extra feature can compensate for a missing level.

The fair baseline for Monday is B1 with a level correction estimated on 2024,
inside the training window. Calibrating the correction on 2025-26 would be
fitting the answer.

Report MAE by test year as well as pooled. One pooled number hides exactly this
kind of drift, and it's the drift that will decide the next several weeks.
