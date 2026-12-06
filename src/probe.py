"""Throwaway diagnostics — not part of the model pipeline.

Refits v4 so predictions can be decomposed feature by feature.
"""
import numpy as np
import pandas as pd

from common import load, split, build, score, target_encode_oof

NUM = ["log_area", "storey_mid", "remaining_lease_years", "year",
       "lease_commence_date", "street_dev"]
CAT = ["town", "flat_type", "flat_model"]


def fit_v4():
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)

    y = np.log1p(train["resale_price"])
    tr_town, te_town, _, _ = target_encode_oof(train, test, "town", y, k=15)
    tr_street, te_street, _, _ = target_encode_oof(train, test, "street_name", y, k=15)

    train = train.assign(street_dev=tr_street - tr_town)
    test = test.assign(street_dev=te_street - te_town)

    model = build(NUM, CAT)
    mae, _, pred, _ = score(model, train, test, NUM, CAT)
    print(f"refit MAE S${mae:,.0f}  (expect 51,253)\n")
    return model, train, test, pred


def decompose(model, test, idx):
    row = test.loc[[idx]]
    Z = model.named_steps["pre"].transform(row[NUM + CAT])
    if hasattr(Z, "toarray"):
        Z = Z.toarray()                      # sparse -> dense
    z = np.asarray(Z)[0]

    names = model.named_steps["pre"].get_feature_names_out()
    coef = model.named_steps["lr"].coef_
    intercept = model.named_steps["lr"].intercept_

    contrib = pd.Series(coef * z, index=names).sort_values()
    total = intercept + contrib.sum()

    print(f"--- row {idx}: {row.street_name.iloc[0]} {row.flat_type.iloc[0]} "
          f"{row.floor_area_sqm.iloc[0]:.0f}sqm  actual S${row.resale_price.iloc[0]:,.0f}")
    print(f"  intercept S${np.expm1(intercept):,.0f}   prediction S${np.expm1(total):,.0f}")
    print("  upward:")
    for k, v in contrib.tail(6).items():
        print(f"    {k:38s} {v:+.3f}  ({100*(np.exp(v)-1):+.0f}%)")
    print("  downward:")
    for k, v in contrib.head(4).items():
        print(f"    {k:38s} {v:+.3f}  ({100*(np.exp(v)-1):+.0f}%)")
    print()


if __name__ == "__main__":
    model, train, test, pred = fit_v4()
    for i in [226363, 227854, 227858, 224616]:
        decompose(model, test, i)
