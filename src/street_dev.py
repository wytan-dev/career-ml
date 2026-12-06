"""Linear model v4 — street encoded as deviation from its own town."""
import numpy as np
import pandas as pd

from common import load, split, build, score, log_row, target_encode_oof
from sklearn.metrics import mean_absolute_error

V3_MAE = 51_255
NUM = ["log_area", "storey_mid", "remaining_lease_years", "year",
       "lease_commence_date", "street_dev"]
CAT = ["town", "flat_type", "flat_model"]


def main():
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)

    y = np.log1p(train["resale_price"])

    tr_town, te_town, _, _ = target_encode_oof(train, test, "town", y, k=15)
    tr_street, te_street, street_stats, unseen = target_encode_oof(
        train, test, "street_name", y, k=15
    )

    train = train.assign(street_dev=tr_street - tr_town)
    test = test.assign(street_dev=te_street - te_town)

    print(f"street_dev range train: {train.street_dev.min():.3f} .. {train.street_dev.max():.3f}")
    print(f"street_dev range test : {test.street_dev.min():.3f} .. {test.street_dev.max():.3f}")
    print(f"streets {len(street_stats)}  unseen test rows {unseen}")

    model = build(NUM, CAT)
    mae, rmse, pred, pred_log = score(model, train, test, NUM, CAT)

    print(f"\nv3  MAE S${V3_MAE:,}")
    print(f"v4  MAE S${mae:,.0f}  RMSE(log) {rmse:.4f}")
    print(f"change vs v3: {100*(V3_MAE-mae)/V3_MAE:+.1f}%")
    print(f"bias: actual {test.resale_price.mean():,.0f} vs pred {pred.mean():,.0f}")

    pred_tr = np.expm1(model.predict(train[NUM + CAT]))
    mae_tr = mean_absolute_error(train["resale_price"], pred_tr)
    print(f"train MAE S${mae_tr:,.0f}  test S${mae:,.0f}  gap {100*(mae/mae_tr-1):.1f}%")

    resid = test["resale_price"] - pd.Series(pred, index=test.index)
    print("\nproblem rows:")
    print(test.assign(pred=pred).loc[[226363, 227854, 227855, 227858, 224616],
          ["town", "street_name", "flat_type", "floor_area_sqm",
           "resale_price", "street_dev", "pred"]])

    print("\nby year:")
    print(resid.groupby(test.month.dt.year).agg(["mean", "count"]).round(0))

    log_row("2026-12-06", "linreg_v4_street_dev",
            "v2 features + street TE centred on town TE (k=15)",
            "MAE_SGD", mae,
            f"{100*(V3_MAE-mae)/V3_MAE:+.1f}% vs v3; gap {100*(mae/mae_tr-1):.1f}%")


if __name__ == "__main__":
    main()
