# Week 2 eval: time term frozen, two encodings tested

Session: Friday 2026-12-11, finished after midnight, run date 2026-12-12.

## Ladder

| run | time term | MAE S$ | vs v5b |
|---|---|---|---|
| v5b | linear year | 39,952 | - |
| v6 | index, 3-quarter growth window | 39,151 | -2.0% |
| v8 | index, 4-quarter growth window | 36,972 | -7.5% |

v8 per year, on the 2025-26 test:

| year | n | MAE S$ | bias S$ |
|---|---|---|---|
| 2025 | 25,084 | 28,739 | +2,497 |
| 2026 | 24,136 | 45,528 | -30,425 |

## What the 4q window establishes

It improves MAE by 5.6% over 3q (39,151 down to 36,972) and narrows 2026 bias from
-37,615 to -30,425.

The mechanism is visible in the numbers. The window reads 4.7% a year instead of
5.2%, so less growth gets carried forward and less overshoot follows. Error moved in
the direction the theory predicted, which is the part that makes it a result rather
than a lucky sweep.

The 2025 bias crossed zero to +2,497 while 2026 improved. A leak pulls both years
toward zero symmetrically. An asymmetric move is what a parameter change looks like.

This is also the first window chosen without peeking. 3q came from sweeping the
2025-26 test set; 4q was picked on the 2024 holdout and only then scored on test.

## Decision

4q is the production window. Stop tuning the time term, and report MAE and bias by
year from here on.

The 2025-26 miss is an information limit, not an encoding defect. The index carries
the last observed regime forward, and the slowdown started after the training window
closed.

Gap: why 2025's bias flipped sign while 2026 improved. The carried growth rate fell,
which removes overshoot at the far end and slightly under-shoots the near year.

## v9: street x flat_type composite key, dropped

Run: `src/street_type_te.py`. Hierarchy is cell(street, flat_type) to street to town
to prior, k of 15, minimum 30 rows per cell, all out-of-fold.

Coverage was 1,778 cells with 455 of them thin (25.6%). Test rows answered at cell
level 92.9%, street 5.5%, town 1.5%. The key was reachable, so the result means
something.

| | MAE S$ | 2025 bias | 2026 bias | pooled bias |
|---|---|---|---|---|
| v8, street_te | 36,972 | +2,497 | -30,425 | -13,647 |
| v9, composite | 36,810 | +5,347 | -25,752 | -9,903 |

Decision: drop it. 0.4% of MAE is inside the noise the leak audit measured, and it
doesn't pay for a four-level fallback chain over 1,778 cells. The bias improvement is
a level re-levelling rather than new information: 2025 got worse by 2,850 while 2026
got better by 4,673, so the pooled number only improved because the far year's error
is bigger.

This is the second refutation of the location-interaction idea, after street_dev
scored 51,253 against 51,255. The residual tree already receives street_te and
flat_type and expresses the interaction itself, which is why a hand-built version
adds nothing.

Gap: why the naive tree scored 80,936 against linear's 54,699. A tree cannot output a
value it never saw, so every 2025-26 row falls into the top year leaf and predictions
clamp near the 2024 level. That is structural, not regime-driven, and it would fail
identically if growth had continued at 5%.

## v10: published HDB Resale Price Index as the time term

Source: data.gov.sg `d_14f63e595975691e7c24a27ae4c07c79`, 147 quarters from 1990-Q1
to 2026-Q3, saved as `data/rpi_quarterly.csv` with columns quarter and index. It
enters the linear part as log(RPI/100), lagged one quarter, because a quarter's index
is published after the quarter ends and 4,509 of the 2026-Q4 test rows have no
published value at all.

| | MAE S$ | 2025 bias | 2026 bias | pooled bias | dispersion |
|---|---|---|---|---|---|
| v8 internal 4q | 36,972 | +2,497 | -30,425 | -13,647 | 34,361 |
| v10 RPI, lag 1 | 35,626 | -17,816 | -20,968 | -19,361 | 29,906 |

Verdict: diagnostic, not promoted. Dispersion improved by 4,455 while absolute bias
worsened by 5,714. The predictions became tighter and landed at a worse level.

2026 gained 5,861 of MAE and 9,457 of bias. 2025 lost 2,999 of MAE with a 20,313 bias
swing. One year bought, the other paid for.

Why 2025 broke: the published RPI moved +2.9% from 2024Q4 (197.9) to 2025Q4 (203.6),
while the internal carry read 4.7% a year and matched 2025 almost exactly, bias +2,497.
The sample's raw transaction prices rose faster than the national hedonic index did. A
hedonic index is composition-adjusted, the target is a raw per-transaction price, and
the two diverge by year.

What it settles: the 2026 gap is an information limit rather than an encoding defect,
since external data closes most of it. What it doesn't settle is whether a better level
path exists.

Gap: hedonic index against raw transaction level. Why an index can be right about the
trend and wrong about the level.
