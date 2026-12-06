"""Linear model v2 — log area, flat_model, lease_commence_date."""
import numpy as np
import pandas as pd
from common import load, split, build, score, log_row, BAR_MAE

NUM = ["log_area", "storey_mid", "remaining_lease_years", "year", "lease_commence_date"]
CAT = ["town", "flat_type", "flat_model"]
V1_MAE = 54_699


def main():
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)

    print("missing:", train[NUM + CAT].isna().sum().sum(),
          "| area min:", df.floor_area_sqm.min())

    model = build(NUM, CAT)
    mae, rmse, pred, pred_log = score(model, train, test, NUM, CAT)

    print(f"v1  MAE S${V1_MAE:,}   RMSE(log) 0.1067")
    print(f"v2  MAE S${mae:,.0f}   RMSE(log) {rmse:.4f}")
    print(f"change vs v1: {100*(V1_MAE-mae)/V1_MAE:+.1f}%")
    print(f"bias: actual {test.resale_price.mean():,.0f} vs pred {pred.mean():,.0f}")

    resid = test["resale_price"] - pd.Series(pred, index=test.index)
    print("\nby flat type:"); print(
        test.assign(e=resid).groupby("flat_type")["e"].mean().round(0).sort_values())
    print("\nby year:"); print(resid.groupby(test.month.dt.year).agg(["mean","count"]).round(0))
    print("MAE by year:", resid.abs().groupby(test.month.dt.year).mean().round(0))
    print("\nmaisonette check:")
    print(test.assign(pred=pred).loc[[224616],
          ["town","flat_type","floor_area_sqm","resale_price","pred"]])

    log_row("2026-12-06", "linreg_v2_features",
            "log_area + flat_model + lease_commence_date",
            "MAE_SGD", mae, f"{100*(V1_MAE-mae)/V1_MAE:+.1f}% vs v1")
    log_row("2026-12-06", "linreg_v2_features",
            "log_area + flat_model + lease_commence_date",
            "RMSE_LOG", rmse, "v2")


if __name__ == "__main__":
    main()
