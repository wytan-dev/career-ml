# v7 — time index validated on a 2024 holdout

## Setup

Train on everything before 2024, score 2024 only. Same features in every variant
(log_area, storey_mid, remaining_lease_years, town, flat_type, flat_model); only the
time term changes. 169,150 training rows against 27,832 holdout rows, 28 quarters
against 4.

Why 2024: it's a year whose answer is already visible, so it separates "the index
carries real signal" from "the index was tuned to 2025-26".

## Results

| variant | MAE S$ | bias S$ | RMSE(log) | growth read |
|---|---|---|---|---|
| index 4q | 44,903 | +836 | 0.0942 | +4.56%/yr |
| index 8q | 44,956 | -3,405 | 0.0940 | +5.67%/yr |
| index 12q | 45,597 | -9,683 | 0.0947 | +7.29%/yr |
| linear year | 53,288 | +35,150 | 0.1128 | - |

## What it establishes

The carry-forward index is not a 2025-26 artefact. On a year it never saw, it beats
the linear year term by 15.7% (53,288 down to 44,903) and cuts bias from +35k to
+0.8k.

Window choice is invisible in MAE, with a 1.55% spread, and obvious in bias, with a
10,519 spread that moves monotonically with window length. A longer window reaches
back through the 2021-22 surge, reads a higher growth rate as a result, and
overshoots.

The linear year term is mis-specified at both ends: +35k under-prediction on 2024,
-37k over-prediction on 2026. One slope cannot follow a curved level path.

Sanity check: the earlier run of this same experiment on v2 features scored 55,252 on
Dec 5. The 53,288 here is the same experiment with a different feature set, so the
harness is consistent.

## Decision

Keep the 4q window, stop tuning the time term, report MAE by year from here on. The
2025-26 miss is an information limit: the index carries the last observed regime
forward, and the slowdown began one quarter after the training window closed.

## What this does not prove

That 4q is the right window for the future. It is the best of four options on one
holdout year, which is evidence, not proof. If the next regime break lands inside the
training window it will be visible and the index will follow it; if it lands after,
none of these four will help.

gap: why the same 4q method is right on 2024 and wrong on 2025-26, namely where the
regime break falls relative to the training window. Inside means visible, after means
invisible.
