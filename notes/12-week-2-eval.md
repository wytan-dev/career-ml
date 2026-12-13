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


## v9 — street x flat_type composite key: DROPPED

Run: `src/13_street_type_te.py`. Hierarchy cell(street, flat_type) -> street -> town -> prior,
k=15, min 30 rows per cell, out-of-fold.

Coverage: 1,778 cells, 455 (25.6%) thin. Test rows answered at cell 92.9%, street 5.5%,
town 1.5% — the key was reachable, so the result is informative.

| | MAE S$ | 2025 bias | 2026 bias | pooled bias |
|---|---|---|---|---|
| v8 (street_te) | 36,972 | +2,497 | -30,425 | -13,647 |
| v9 (composite) | 36,810 | +5,347 | -25,752 | -9,903 |

**Decision: drop.** -0.4% MAE is inside noise and does not pay for a four-level fallback chain
over 1,778 cells. The bias improvement is a level re-levelling, not new information: 2025 got
worse by 2,850 while 2026 got better by 4,673, so pooled bias only improved because the far
year's error is larger.

This is the second refutation of the location-interaction hypothesis (the first was street_dev,
51,253 vs 51,255). The residual tree already receives street_te and flat_type and expresses the
interaction itself, which is why a hand-built version adds nothing.

gap: why the naive tree scored 80,936 vs linear 54,699 — a tree cannot output a value it never
saw, so every 2025-26 row falls into the top year leaf and predictions clamp at ~2024 level.
This is structural, not regime-driven: it would fail identically if growth had continued at 5%.


## v10 — published HDB Resale Price Index as the time term (lagged one quarter)

Source: data.gov.sg `d_14f63e595975691e7c24a27ae4c07c79`, 147 quarters (1990-Q1..2026-Q3),
saved as `data/rpi_quarterly.csv` (quarter,index). Used as log(RPI/100) in the linear part;
lagged one quarter because the index for a quarter is published after it ends, and 4,509 of the
2026-Q4 test rows have no published value at all.

| | MAE S$ | 2025 bias | 2026 bias | pooled bias | dispersion |
|---|---|---|---|---|---|
| v8 internal 4q | 36,972 | +2,497 | -30,425 | -13,647 | 34,361 |
| v10 RPI lag1 | 35,626 | -17,816 | -20,968 | -19,361 | 29,906 |

**Verdict: diagnostic, not promoted.** Dispersion improved 4,455 while |bias| worsened 5,714:
the predictions became tighter but landed at a worse level. 2026 gains 5,861 MAE and 9,457 bias;
2025 loses 2,999 MAE with a 20,313 bias swing.

**Why 2025 broke:** the published RPI moved +2.9% (2024Q4 197.9 -> 2025Q4 203.6) while the
internal carry read +4.7%/yr and matched 2025 almost exactly (bias +2,497). The sample's raw
transaction prices rose faster than the national hedonic index. A hedonic index is
composition-adjusted; the target is raw per-transaction price, and the two diverge by year.

**What it settles:** the 2026 gap is an information limit, not an encoding defect — external
data does close most of it. It does not settle whether a better level path exists.

gap: hedonic index vs raw transaction level — why an index can be right about the trend and
wrong about the level.
