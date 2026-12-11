# Week 2 eval — time term frozen at 4q

Session: Friday 2026-12-11, finished after midnight (run date 2026-12-12).

## Ladder

| run | time term | MAE S$ | vs v5b |
|---|---|---|---|
| v5b | linear `year` | 39,952 | — |
| v6 | index, 3q growth window | 39,151 | -2.0% |
| v8 | index, 4q growth window | 36,972 | -7.5% |

v8 per-year (2025-26 test):

| year | n | MAE S$ | bias S$ |
|---|---|---|---|
| 2025 | 25,084 | 28,739 | +2,497 |
| 2026 | 24,136 | 45,528 | -30,425 |

## What it establishes

- The 4q window improves MAE 5.6% over 3q (39,151 -> 36,972) and narrows the 2026 bias
  from -37,615 to -30,425.
- The mechanism is visible: the window reads 4.7%/yr instead of 5.2%/yr, so less growth is
  carried forward and there is less overshoot. Error moved in the direction theory predicts.
- 2025 bias crossed zero to +2,497 while 2026 improved. A leak would pull both years toward
  zero symmetrically; an asymmetric move is the signature of a parameter change, not leakage.
- This is the first window chosen without peeking: 3q was selected by sweeping the 2025-26
  test, 4q was chosen on the 2024 holdout and only then evaluated on test.

## Decision

4q is the production window. Stop tuning the time term, report MAE and bias by year from
here on. The 2025-26 miss is an information limit, not an encoding defect: the index carries
the last observed regime forward and the slowdown began after the training window closed.

gap: why the 2025 bias flipped sign (+2,497) while 2026 improved - the carried growth rate
fell, which removes overshoot at the far end but slightly under-shoots the near year.
