"""Demonstrate collinearity on the real data (throwaway)."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from common import load, split, build

CAT = ["town", "flat_type", "flat_model"]
BASE = ["log_area", "storey_mid", "year"]

df = load()
df["log_area"] = np.log(df["floor_area_sqm"])
train, test = split(df)
y = np.log1p(train["resale_price"])

# 1. Does the identity hold?
ident = train["remaining_lease_years"] + train["lease_commence_date"] - train["year"]
print("remaining + commence - year:")
print(ident.describe().round(2))

# 2. How related are the two lease columns?
print("\ncorrelation:")
print(train[["remaining_lease_years", "lease_commence_date", "year"]].corr().round(3))

# 3. Fit WITH both lease columns
A = build(BASE + ["remaining_lease_years", "lease_commence_date"], CAT)
A.fit(train[BASE + ["remaining_lease_years", "lease_commence_date"] + CAT], y)
coefA = pd.Series(A.named_steps["lr"].coef_,
                  index=A.named_steps["pre"].get_feature_names_out())
predA = np.expm1(A.predict(test[BASE + ["remaining_lease_years", "lease_commence_date"] + CAT]))
print(f"\nA) both lease cols : MAE S${mean_absolute_error(test.resale_price, predA):,.0f}")
print(coefA[["num__remaining_lease_years", "num__lease_commence_date"]].round(3))

# 4. Fit WITHOUT lease_commence_date
B = build(BASE + ["remaining_lease_years"], CAT)
B.fit(train[BASE + ["remaining_lease_years"] + CAT], y)
coefB = pd.Series(B.named_steps["lr"].coef_,
                  index=B.named_steps["pre"].get_feature_names_out())
predB = np.expm1(B.predict(test[BASE + ["remaining_lease_years"] + CAT]))
print(f"\nB) remaining only  : MAE S${mean_absolute_error(test.resale_price, predB):,.0f}")
print(coefB[["num__remaining_lease_years"]].round(3))
