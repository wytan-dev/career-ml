# v5: tree baseline (2026-12-08)

Same split, same target (log1p price), three models.

| model | MAE S$ | against the 51,253 bar |
|---|---|---|
| linear only, lease_commence_date dropped | 50,968 | 0.6% better |
| naive LGBM with year | 80,936 | 57.9% worse |
| residual model | 39,952 | 22.0% better |

## Why the naive tree fails

Its mean prediction was 574k and 587k against actuals of 653k and 668k. Flat-lined
at the 2024 level.

Not a weak model, a structural limit: a tree reports the average of the nearest bin
it saw, and the highest year in training is 2024. Every 2025-26 row inherits a
2024-level prediction because there is nothing else it can inherit.

Proof is the per-year breakdown: MAE 78,967 in 2025 and 82,983 in 2026, worsening
as the test period moves further from the training window.

## Why the residual model works, and the flaw it inherits

Splitting the job gives each half what it's good at. Linear handles the trend and
extrapolates it; the tree handles the interactions (size against lease, street
against flat type) without needing to know the year.

Per-year MAE 29,433 and 50,884. That's a large improvement in 2025 and a smaller one
in 2026, and the 2026 number has a signature: mean error -37,477, meaning the model
over-predicts the most recent year by roughly that much.

The cause is the linear year term, still assuming about 5% a year while 2025 into
2026 grew 2.4%. The tree cannot correct it, because the tree never sees year.

## Decisions

- Keep street_te. It ranks second in the residual model's importances. The encoding
  was never useless, it was unusable in an additive model.
- Next: fix the time term, either a recency window over 2021-2024 or a carry-forward
  index. Re-measure 2026 before adding any single new feature.
- Then: the street x flat_type composite key.
