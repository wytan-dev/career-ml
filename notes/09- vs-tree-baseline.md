# v5: tree baseline (2026-12-08)

## Results (same split, target log1p(price))
- naive LGBM, `year` included: **80,936** (+57.9% vs 51,253)
  mean prediction 574k / 587k vs actual 653k / 668k → flat-lined at the 2024 level
- linear only, no `lease_commence_date`: **50,968**
- **residual model: 39,952 (−22.0%)**
  linear owns `year`, LGBM learns residuals without `year`

## Why the naive tree fails
A tree outputs the average of the nearest bin it saw. The highest year in training is 2024,
so every 2025-26 row inherits a 2024-level prediction. Not a weak model — a structural limit.
Proof: MAE by year 78,967 / 82,983, worsening with distance.

## Why the residual model works, and its one flaw
Splitting labour gives the tree what it is good at (interactions: size x lease, street x type)
while linear extrapolation keeps the trend. Per-year MAE 29,433 / 50,884.
2026 mean error −37,477 = the linear year term still assuming ~5%/yr while actual 2025->26
growth was +2.4%. The tree cannot correct it because it never sees `year`.

## Decisions
- Keep `street_te`: 2nd in residual importances (52,229). The encoding was not useless,
  it was unusable in an additive model.
- Next: fix the time term — recency-window trend (2021-2024) or a carry-forward index —
  and re-measure 2026 before adding any new feature.
- Then: `street x flat_type` composite key.
