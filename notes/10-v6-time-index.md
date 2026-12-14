# v6: time index, and the limit of time encodings (2026-12-09)

## Leak audit on v5b

| encoding | MAE S$ |
|---|---|
| leaky, computed over the whole frame | 38,696 |
| honest, out-of-fold | 39,106 |

About a 1% difference, so street averages carry little signal and the 39,952 was
not bought with leakage. The in-sample figure of 24,512 against a 39,106 test score
is a 60% gap, which is ordinary tree overfit rather than cheating.

Consequence worth holding onto: differences of a few hundred dollars between tree
variants are inside the noise, not evidence of progress.

## v6

Build a quarterly median of log price, shift it four quarters so no row can see its
own quarter, then extend past 2024Q4 using recent quarterly growth.

| | MAE S$ | bias S$ |
|---|---|---|
| pooled | 39,151 | |
| 2025 | 28,821 | -23, effectively unbiased |
| 2026 | 49,886 | -37,615, over-predicting |

That's 2.0% better than v5b's 39,952, and the 2026 bias is untouched to within a
couple of hundred dollars.

## The finding

The implied growth rate is 5.2% a year, down from 5.8% with an eight-quarter window.
The recent quarterly differences really are about 1.3% per quarter, so the rate is a
property of the data rather than of the tuning. The training period says roughly 5%
a year. The test period grew 2.4%.

Three encodings, three mechanisms, one error:

| model | 2026 behaviour |
|---|---|
| naive tree | MAE 82,983, frozen at the 2024 level |
| linear year term | bias -37,477, extrapolating 5%/yr |
| carry-forward index | bias -37,615, extrapolating 5.2%/yr |

Different machinery, same miss, because all three estimate the trend from data that
ends before the slowdown starts.

Decision: treat the 2026 bias as an information limit, report MAE by year, and then
either accept it or feed in a published price index. The second option is legitimate
at inference time, but the note has to say clearly that it is an external input and
not something the model learned.

## Next

- Validate the growth-window choice on a 2024 holdout. Worth stating why: today's
  window was chosen by looking at test performance, which is peeking, and the
  holdout is what replaces that with evidence.
- Then the street x flat_type composite key, the interaction none of these models
  can express.
