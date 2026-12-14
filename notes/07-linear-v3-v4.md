# v3, v2 features plus out-of-fold smoothed street encoding

No improvement in MAE. Three findings came out of it anyway, and they are worth
keeping.

## Centring a feature on its parent changes nothing

street_dev = street_te - town_te was meant to isolate "this street against its own
town". It can't, because town is already a one-hot dummy, and a dummy absorbs any
per-town constant. The model rebuilds the identical information and predictions
land the same to the dollar.

That took 20 minutes to discover rather than a week of assuming the feature worked.

## The lease columns are exactly collinear

remaining_lease_years + lease_commence_date - year = 99. Three columns, one fact,
which is why the coefficients look strange: on Rowell Road, remaining_lease_years
sits at +0.424 and lease_commence_date at -0.420, cancelling each other out.

The fit itself is fine. It's the coefficients that are arbitrary, because OLS can
distribute the credit any way it likes when the columns are redundant.

Drop lease_commence_date. State plainly that MAE will not move, since OLS reaches
the same fitted values either way. Removing it buys interpretable coefficients,
nothing else.

## Street encoding cannot express the thing that matters

In the contribution breakdown, street_dev shifts predictions by 2 to 3%. What
actually carries the prediction is town, flat_type, log_area and year.

Concretely: Depot Road's 4-room flats inherit Bukit Merah's +24% town premium even
though they sell 30 to 40% below the town average.

"Cheap for its town and cheap for its flat type" is a multiplicative statement, and
an additive model cannot represent it no matter how the location is encoded.
