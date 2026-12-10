# v7 — time index validated on a 2024 holdout

## Setup
Train < 2024, score 2024 only. Same features in every variant
(`log_area`, `storey_mid`, `remaining_lease_years`, town, flat_type, flat_model);
only the time term changes. 169,150 train rows / 27,832 holdout rows, 28 vs 4 quarters.

## Results (2024 holdout)

| variant | MAE S$ | bias S$ | RMSE(log) | growth read |
|---|---|---|---|---|
| index 4q | 44,903 | +836 | 0.0942 | +4.56%/yr |
| index 8q | 44,956 | -3,405 | 0.0940 | +5.67%/yr |
| index 12q | 45,597 | -9,683 | 0.0947 | +7.29%/yr |
| linear year | 53,288 | +35,150 | 0.1128 | — |

## What it establishes
- The carry-forward index is not a 2025-26 artefact: on a year it never saw it beats
  the linear year term by 15.7% (53,288 -> 44,903) and cuts bias from +35k to +0.8k.
- Window choice is invisible in MAE (1.55% spread) but obvious in bias (10,519 spread,
  monotone with window length). Longer window reaches back through the 2021-22 surge
  and reads a higher growth rate, so it overshoots.
- Linear year is mis-specified at both ends: +35k under-prediction on 2024,
  -37k over-prediction on 2026. One slope cannot follow a curved level path.
- Sanity: earlier v2-feature run of the same experiment scored 55,252 (Dec 5);
  53,288 here is the same experiment with a different feature set - harness is consistent.

## Decision
Keep the 4q window, stop tuning the time term, report MAE by year from here on.
The 2025-26 miss is an information limit: the index carries the last observed regime
forward, and the slowdown began one quarter after the training window closed.

gap: why the same 4q method is right on 2024 and wrong on 2025-26 - the timing of the
regime break relative to the training window (inside = visible, after = invisible).
