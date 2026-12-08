"""v5b - linear handles time, LightGBM learns the residual structure."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

from common import load, split, build, target_encode_oof, log_row

NUM = ["log_area", "storey_mid", "remaining_lease_years", "year", "street_te"]
CAT = ["town", "flat_type", "flat_model"]
GBM_NUM = [c for c in NUM if c != "year"]      # tree never sees year
LINEAR_BAR = 51_253
V3_WITHOUT_COMMENCE = 50_818                   # expected linear bar after the lease drop


def design(d, num, cat):
    return pd.concat(
        [d[num].reset_index(drop=True),
         pd.get_dummies(d[cat], dtype=float).reset_index(drop=True)],
        axis=1,
    )


def main():
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)

    y = np.log1p(train["resale_price"])
    tr_te, te_te, _, _ = target_encode_oof(train, test, "street_name", y, k=15)
    train = train.assign(street_te=tr_te)
    test = test.assign(street_te=te_te)

    # --- 1. linear part, fitted on ALL training rows (OLS needs no validation)
    lin = build(NUM, CAT)
    lin.fit(train[NUM + CAT], y)
    lin_tr = lin.predict(train[NUM + CAT])
    lin_te = lin.predict(test[NUM + CAT])

    mae_lin = mean_absolute_error(test.resale_price, np.expm1(lin_te))
    print(f"linear only (no lease_commence) MAE S${mae_lin:,.0f}")

    resid = y - lin_tr

    # --- 2. tree on residuals, early stopping on 2024
    Xtr = design(train, GBM_NUM, CAT)
    Xte = design(test, GBM_NUM, CAT).reindex(columns=Xtr.columns, fill_value=0.0)

    fit_mask = (train.month < "2024-01-01").values
    params = dict(n_estimators=4000, learning_rate=0.03, num_leaves=63,
                  min_child_samples=40, subsample=0.9, subsample_freq=1,
                  colsample_bytree=0.8, random_state=0, verbose=-1)

    probe = lgb.LGBMRegressor(**params)
    probe.fit(Xtr[fit_mask], resid[fit_mask],
              eval_set=[(Xtr[~fit_mask], resid[~fit_mask])], eval_metric="l1",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best = probe.best_iteration_ or params["n_estimators"]
    print(f"best_iteration {best}")

    # --- 3. refit on all residuals, then correct the linear prediction
    gbm = lgb.LGBMRegressor(**{**params, "n_estimators": best})
    gbm.fit(Xtr, resid)

    pred = np.expm1(lin_te + gbm.predict(Xte))
    mae = mean_absolute_error(test.resale_price, pred)

    print(f"\nlinear           S${mae_lin:,.0f}")
    print(f"naive tree       S$80,936  (+57.9%)")
    print(f"residual tree    S${mae:,.0f}  ({100*(mae-LINEAR_BAR)/LINEAR_BAR:+.1f}% vs 51,253)")

    resid_te = test.resale_price - pd.Series(pred, index=test.index)
    print("\nMAE by year:", resid_te.abs().groupby(test.month.dt.year).mean().round(0).to_dict())
    print("mean error by year:", resid_te.groupby(test.month.dt.year).mean().round(0).to_dict())

    # where did the tree help most? feature importance on the residual model
    imp = pd.Series(gbm.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
    print("\ntop residual features:"); print(imp.head(10))

    log_row("2026-12-07", "lgbm_residual",
            "linear(year) + LGBM on residuals, street_te, no lease_commence",
            "MAE_SGD", mae, f"{100*(mae-LINEAR_BAR)/LINEAR_BAR:+.1f}% vs linear bar")


if __name__ == "__main__":
    main()
