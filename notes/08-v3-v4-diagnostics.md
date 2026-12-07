# Diagnostics: street encoding, collinearity, and the linear ceiling (2026-12-06)

## What was run
- v3 — street target encoding, out-of-fold, k=15: **MAE 51,255** (+2.6% vs v2 52,618), gap 20.9%
- v4 — street centred on town (`street_dev = street_te − town_te`): **51,253** (+0.0%)
- lease audit — A (both lease cols) 52,618, B (remaining only) **52,214**

## Findings

**1. Near-collinearity, not exact** (I first claimed an exact identity; the data refuted it)
r(remaining_lease, lease_commence) = **+0.987**; r(remaining_lease, year) = **−0.026**.
`remaining + commence − year` has mean 49.9 and **sd 28.1** → not constant.
Consequence: coefficients unstable and arbitrary (−0.319 / +0.460 cancelling), predictions sound.
Why the check mattered: exact collinearity would leave MAE untouched when a column is dropped;
it moved 404, so the pair was only near-collinear. corrected: removal helps even when the
algebra looks neutral, because near-collinearity inflates coefficient variance.

**2. `remaining_lease_years` is computed at the dataset build date, not at sale.**
A 2017 sale and a 2024 sale of the same block carry the same value. Mild look-ahead, and it
removes any ability to explain price change over time. corrected: this is why it is almost a
copy of `lease_commence_date`.

**3. Centring a child encoding on its parent is algebraically null when the parent is a dummy.**
`town` one-hot can absorb any per-town constant, so `street_te` and `street_dev` fit identically.
Centring only matters when the parent is absent, or under regularisation.

**4. One linear street term cannot express "cheap for its town AND its flat type".**
That is an interaction. Street encoding moved predictions 2–3% because it competes with a strong
town dummy; the 2.0–2.7× within-town spread is real but not reachable additively.

**5. Trees cannot extrapolate.**
A tree outputs the average of the nearest bin it saw; past 2024 every row gets the 2024 level.
Feeding `year` to a GBM naively will score ~S$78k, worse than 51,253, for structural reasons.

## Decisions
- Drop `lease_commence_date`; keep `remaining_lease_years` and `year`. Expected v5 ≈ 50.8k.
- Stop feature engineering on the linear model after one more variant.
- Monday: tree model via the **residual approach** — linear handles `year`, GBM learns the rest.
- Add `street_name × flat_type` as a composite key; encode it out-of-fold with smoothing.

## gap: items to re-test
- Why "no new information" applies to `2026 − lease_commence_date` (linear transform of a column).
- Leakage: encoding computed before the train/test split — what the inflated score hides.
- Near vs exact collinearity: which one leaves predictions unchanged, and why.
- `remaining_lease + commence − year` is NOT constant in this file — and what that reveals.
