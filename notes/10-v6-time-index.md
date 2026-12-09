# v6: time index, and the limit of time encodings (2026-12-09)

## Leak audit (v5b)
- leaky whole-frame encoding: 38,696 vs honest OOF 39,106 → ~1% difference.
  Street averages carry little signal, so 39,952 was not bought with leakage.
- in-sample 24,512 vs test 39,106 (60% gap) = ordinary tree overfit, not cheating.
  Consequence: small differences between tree variants are within noise.

## v6
Quarterly median log price, shifted 4 quarters (no row sees its own quarter),
extrapolated past 2024Q4 with recent quarterly growth.
- MAE **39,151** (−2.0% vs v5b 39,952)
- 2025: MAE 28,821, bias −23 (effectively unbiased)
- 2026: MAE 49,886, bias −37,615 (unchanged from v5b's −37,477)

## The finding
Implied growth 5.2%/yr (was 5.8% with an 8-quarter window). The recent quarterly
diffs really are ~1.3%/quarter, so the rate is not a tuning artefact: the training
data says ~5%/yr, the test period grew 2.4%/yr.

Three models, three mechanisms, one error:
  naive tree (frozen) 2026 MAE 82,983 | linear year (5%/yr) bias −37,477 | index (5.2%/yr) bias −37,615

Decision: treat the 2026 bias as an information limit, report MAE per year, and either
(a) accept it, or (b) feed an exogenous published price index (legitimate at inference
time, but must be labelled as an external input, not something learned from the data).

## Next
- Validate growth-window choice on a 2024 holdout (today's window was picked on test = peeking).
- Then `street × flat_type` composite key, which is the interaction the models still lack.
