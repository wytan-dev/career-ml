"""v5a - naive LightGBM with year as a feature (expected: extrapolation failure)."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

from common import load, split, target_encode_oof

NUM = ["log_area", "storey_mid", "remaining_lease_years", "year", "street_te"]
CAT = ["town", "flat_type", "flat_model"]
LINEAR_BAR = 51_253


def design(train, test, num, cat):
    def frame(d):
        return pd.concat(
            [d[num].reset_index(drop=True),
             pd.get_dummies(d[cat], dtype=float).reset_index(drop=True)],
            axis=1,
        )
    Xtr, Xte = frame(train), frame(test)
    return Xtr, Xte.reindex(columns=Xtr.columns, fill_value=0.0)


def main():
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)

    y = np.log1p(train["resale_price"])
    tr_te, te_te, _, _ = target_encode_oof(train, test, "street_name", y, k=15)
    train = train.assign(street_te=tr_te)
    test = test.assign(street_te=te_te)

    # hold out 2024 from train for early stopping - never tune on test
    fit_mask = train.month < "2024-01-01"
    Xtr, Xte = design(train, test, NUM, CAT)
    Xfit, Xval = Xtr[fit_mask.values], Xtr[~fit_mask.values]
    yfit, yval = y[fit_mask.values], y[~fit_mask.values]

    model = lgb.LGBMRegressor(
        n_estimators=2000, learning_rate=0.05, num_leaves=63,
        min_child_samples=40, subsample=0.9, subsample_freq=1,
        colsample_bytree=0.8, random_state=0, verbose=-1,
    )
    model.fit(Xfit, yfit, eval_set=[(Xval, yval)], eval_metric="l1",
              callbacks=[lgb.early_stopping(50, verbose=False)])

    pred = np.expm1(model.predict(Xte))
    mae = mean_absolute_error(test["resale_price"], pred)
    print(f"best_iteration {model.best_iteration_}")
    print(f"naive tree MAE S${mae:,.0f}   linear bar S${LINEAR_BAR:,}   "
          f"{100*(mae-LINEAR_BAR)/LINEAR_BAR:+.1f}%")

    # the diagnostic that proves the mechanism
    chk = pd.DataFrame({"year": test.month.dt.year, "pred": pred})
    print("\nmean prediction by sale year:")
    print(chk.groupby("year").pred.mean().round(0))
    print("\nactual mean by year:")
    print(test.groupby(test.month.dt.year).resale_price.mean().round(0))

    resid = test["resale_price"] - pd.Series(pred, index=test.index)
    print("MAE by year:", resid.abs().groupby(test.month.dt.year).mean().round(0).to_dict())


if __name__ == "__main__":
    main()
