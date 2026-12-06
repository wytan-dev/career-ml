"""Linear model v3 — v2 features + out-of-fold smoothed street target encoding."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from common import load, split, build, score, log_row , target_encode_oof

V2_MAE = 52_618
NUM = ["log_area", "storey_mid", "remaining_lease_years", "year",
       "lease_commence_date", "street_te"]
CAT = ["town", "flat_type", "flat_model"]

def main():
    
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)

    y_train = np.log1p(train["resale_price"])       # encode on the LOG target

    tr_te, te_te, stats, n_unseen = target_encode_oof(train, test, "street_name", y_train, k=15)
    train = train.assign(street_te=tr_te)
    test  = test.assign(street_te=te_te)

    print("streets in train:", len(stats))
    print("unseen in test:", n_unseen)
    print("street_te range:", round(train.street_te.min(),2), round(train.street_te.max(),2))
    print("prior (global mean log price):", round(y_train.mean(), 3))
    print(f"sanity: S${np.expm1(train.street_te.min()):,.0f} .. S${np.expm1(train.street_te.max()):,.0f}")
    
    model = build(NUM, CAT)
    mae, rmse, pred, pred_log = score(model, train, test, NUM, CAT)

    print(f"\nv2  MAE S${V2_MAE:,}")
    print(f"v3  MAE S${mae:,.0f}   RMSE(log) {rmse:.4f}")
    print(f"change vs v2: {100*(V2_MAE-mae)/V2_MAE:+.1f}%")
    print(f"bias: actual {test.resale_price.mean():,.0f} vs pred {pred.mean():,.0f}")

    # leakage check: train error vs test error
    pred_tr = np.expm1(model.predict(train[NUM + CAT]))
    mae_tr = mean_absolute_error(train["resale_price"], pred_tr)
    print(f"\ntrain MAE S${mae_tr:,.0f}  test MAE S${mae:,.0f}  gap {100*(mae/mae_tr-1):.1f}%")

    # did the location errors move?
    resid = test["resale_price"] - pd.Series(pred, index=test.index)
    print("\nproblem rows:")
    print(test.assign(pred=pred).loc[[226363, 227854, 227855, 227858, 224616],
          ["town", "street_name", "flat_type", "floor_area_sqm", "resale_price", "pred"]])

    print("\nby year:")
    print(resid.groupby(test.month.dt.year).agg(["mean", "count"]).round(0))
    print("MAE by year:", resid.abs().groupby(test.month.dt.year).mean().round(0))

    log_row("2026-12-06", "linreg_v3_street_te",
            "v2 features + OOF smoothed street TE (k=15)",
            "MAE_SGD", mae, f"{100*(V2_MAE-mae)/V2_MAE:+.1f}% vs v2; train-test gap {100*(mae/mae_tr-1):.1f}%")


if __name__ == "__main__":
    main()
