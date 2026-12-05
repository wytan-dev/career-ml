# Baseline Results

## Time drift dominates the error (2026-12-05)
B0 MAE S$211,861; B1 MAE S$172,816 (+18.4%).
But mean actual S$660,337 vs mean predicted S$492,040 — a S$168,297 (25.5%) uniform
under-prediction. 97% of B1's MAE is this bias, not ranking error. Bias-free
implied error ~S$40,000.
Consequence: (1) `year` must be a feature; (2) the fair baseline for Monday is
B1 corrected with a factor estimated on 2024 (validation), never on the test set;
(3) report MAE by test year, not only pooled.
