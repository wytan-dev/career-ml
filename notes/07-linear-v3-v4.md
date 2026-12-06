# Linear Regression v3 — v2 features + out-of-fold smoothed street target encoding

1. Centring a feature on its parent is algebraically null here. street_dev = street_te − town_te, but town is already a one-hot dummy that can absorb any per-town constant, so the model reconstructs the same information. Identical predictions to the dollar. A useful theorem with a concrete demonstration — and it cost 20 minutes instead of a week of believing it worked.

2. The lease features are exactly collinear. remaining_lease_years + lease_commence_date − year = 99. Three columns, one fact. The proof is in the coefficients: on Rowell Road, remaining_lease_years +0.424 and lease_commence_date −0.420 cancel each other. The model fit is fine; every lease coefficient is arbitrary. Drop lease_commence_date — and be clear that this won't change MAE, because OLS reaches the same fitted values either way.

3. Street encoding cannot express the thing that matters. In the contribution breakdown, street_dev moves predictions 2–3%. The prediction is carried by town + flat_type + log_area + year. Depot Road's 4-rooms inherit Bukit Merah's +24% premium even though they sell 30–40% below the town average. "Cheap for its town and its flat type" is a multiplicative interaction — a purely additive model cannot represent it, however the location is encoded.

