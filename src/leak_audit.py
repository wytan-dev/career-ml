"""Leak audit for v5b: what the tree sees, and what leakage would look like."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

from common import load, split, build, target_encode_oof

NUM = ["log_area", "storey_mid", "remaining_lease_years", "year", "street_te"]
CAT = ["town", "flat_type", "flat_model"]
GBM_NUM = [c for c in NUM if c != "year"]
PARAMS = dict(n_estimators=1000, learning_rate=0.05, num_leaves=63,
              min_child_samples=40, subsample=0.9, subsample_freq=1,
              colsample_bytree=0.8, random_state=0, verbose=-1)


def design(d, num, cat):
    return pd.concat([d[num].reset_index(drop=True),
                      pd.get_dummies(d[cat], dtype=float).reset_index(drop=True)], axis=1)


def run(street_te_train, street_te_test, label):
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)
    train = train.assign(street_te=street_te_train)
    test = test.assign(street_te=street_te_test)

    y = np.log1p(train["resale_price"])
    lin = build(NUM, CAT)
    lin.fit(train[NUM + CAT], y)
    resid = y - lin.predict(train[NUM + CAT])

    Xtr = design(train, GBM_NUM, CAT)
    Xte = design(test, GBM_NUM, CAT).reindex(columns=Xtr.columns, fill_value=0.0)
    gbm = lgb.LGBMRegressor(**PARAMS)
    gbm.fit(Xtr, resid)

    pred = np.expm1(lin.predict(test[NUM + CAT]) + gbm.predict(Xte))
    mae = mean_absolute_error(test.resale_price, pred)
    pred_tr = np.expm1(lin.predict(train[NUM + CAT]) + gbm.predict(Xtr))
    mae_tr = mean_absolute_error(train.resale_price, pred_tr)

    print(f"\n=== {label} ===")
    print(f"in-sample MAE S${mae_tr:,.0f}   test MAE S${mae:,.0f}   "
          f"gap {100*(mae/mae_tr-1):.0f}%")
    print(f"leak columns present: "
          f"{[c for c in Xtr.columns if 'year' in c or 'lease_commence' in c]}")
    return mae


df_all = load()
df_all["log_area"] = np.log(df_all["floor_area_sqm"])
train, test = split(df_all)
y_train = np.log1p(train["resale_price"])

# A. honest out-of-fold encoding (as in v5b)
tr_te, te_te, _, _ = target_encode_oof(train, test, "street_name", y_train, k=15)
run(tr_te, te_te, "A. OOF encoding (v5b)")

# B. WRONG: encoding fitted on the whole frame before splitting
leak = df_all.groupby("street_name").apply(
    lambda g: np.log1p(g.resale_price).mean(), include_groups=False)
run(train.street_name.map(leak).fillna(y_train.mean()),
    test.street_name.map(leak).fillna(y_train.mean()),
    "B. leaky encoding (whole frame before split)")
