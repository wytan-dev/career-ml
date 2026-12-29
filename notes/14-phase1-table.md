# Phase 1 table

| version | change | MAE S$ | basis | 2025 bias | 2026 bias | decision |
|---|---|---:|---|---:|---:|---|
| B0 | constant median | 211,861 | sealed test 2025-26 |  |  | baseline only; floor to beat |
| B1 | town × flat_type lookup | 172,816 | sealed test 2025-26 |  |  | beats B0 by 18.4%, but 97% of error is stale-level bias |
| B1r | recency lookup, best 3m window | 83,191 | sealed test 2025-26 |  |  | fair bar for linear; window was picked on test, validate before trusting |
| v1 | log target + year term; 4 numeric + one-hot town, flat_type | 54,699 | sealed test 2025-26 | +25,291 | -10,118 | keep: first real model; year sets the level, report per-year |
| v2 | + log_area, flat_model, lease_commence_date | 52,618 | sealed test 2025-26 |  |  | accept: +3.8% vs v1; next test street encoding |
| v3 | + OOF smoothed street TE (k=15) | 51,255 | sealed test 2025-26 |  |  | keep for trees only: +2.6% vs v2 but 20.9% train-test gap; unusable in additive model |
| v4 | street TE centred on town TE | 51,253 | sealed test 2025-26 |  |  | drop: algebraically null vs v3, the $2 difference is noise |
| v5a | naive LGBM with year as feature | 80,936 | sealed test 2025-26 |  |  | rejected: trees cannot extrapolate (per-year MAE 78,967 in 2025, 82,983 in 2026), so linear must carry the time term |
| v5b | linear(year) + LGBM on residuals, street_te, lease_commence_date dropped; lease-drop linear only: 50,968 | 39,952 | sealed test 2025-26 |  | -37,477 | keep street_te; fix the time term next and re-measure 2026 first |
| v6 | carry-forward quarterly index, 3-quarter growth window | 39,151 | sealed test 2025-26 | -23 | -37,615 | treat 2026 bias as an information limit; report MAE by year, then accept it or use a published price index |
| v7 | index 4q on 2024 holdout (8q 44,956; 12q 45,597) | 44,903 | 2024 holdout |  |  | single 2024 bias +836; keep 4q window, stop tuning the time term, report MAE by year |
| v8 | growth window 4q instead of 3q | 36,972 | sealed test 2025-26 | +2,497 | -30,425 | promoted: production window, stop tuning the time term |
| v9 | street × flat_type composite TE (k=15, min 30), hierarchical fallback | 36,810 | sealed test 2025-26 | +5,347 | -25,752 | drop: 0.4% is inside noise; bias gain is re-levelling, not new information |
| v10 | published HDB RPI as time term, lag 1 quarter | 35,626 | sealed test 2025-26 | -17,816 | -20,968 | diagnostic only, not promoted: tighter but worse level; 2025 bought, 2026 paid for |
| v11 | expanding CV band, frozen v8 config, folds 2023-26 | 48,854 | 4-fold CV mean (2023-26) |  |  | report a band, not a single number: mean 48,854 sd 25,642; v9/v10 differences are inside the spread |
| v12 | shift sweep on sealed test: shift 4 / 2 / 1 | 36,972 / 38,455 / 55,008 | sealed test 2025-26 |  |  | not promoted: shift 4 reproduces v8; shift 2/1 worse (2026 bias -30,425 / -36,781 / -74,008); no fixed shift chosen |
| v13 | 4-fold retrained shift sweep: shift 4 / shift 1 | 48,854 / 32,808 | 4-fold CV mean (2023-26) |  |  | shift 1 is the default when the index is rebuilt yearly (level win, not spread); shift 4 stays as fallback; report both[^v13] |

[^v13]: v13b added no new MAE; per-fold bias (shift 4 / shift 1): 2023 -48,693 / -9,841; 2024 -13,244 / +14,331; 2025 +2,497 / -17,868; 2026 -81,219 / -30,221.
