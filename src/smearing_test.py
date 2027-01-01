"""Duan's smearing on the frozen v8 model: is the low level a transform artefact?

The model fits log1p(price) and inverts with expm1, which returns a conditional
median rather than a mean. Duan's smearing multiplies predictions by the mean of
exp(residual) measured on the training rows to recover the mean. The test from
notes/13: if the per-year bias moves toward zero, part of what looked like a
regime effect was the log transform all along.

Run from the repo root:  python src/smearing_test.py
"""
import numpy as np

from common import build, load, split, target_encode_oof
import index_4q


def main():
    import lightgbm as lgb

    v6 = index_4q.v6
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)

    y = np.log1p(train["resale_price"])
    tr_te, te_te, _, _ = target_encode_oof(train, test, "street_name", y, k=15)
    train = train.assign(street_te=tr_te)
    test = test.assign(street_te=te_te)

    lagged, growth = index_4q.build_index(train, index_4q.WINDOW)
    train = train.assign(idx=v6.attach_index(train, lagged, growth))
    test = test.assign(idx=v6.attach_index(test, lagged, growth))

    lin = build(v6.LIN, v6.CAT)
    lin.fit(train[v6.LIN + v6.CAT], y)
    resid = y - lin.predict(train[v6.LIN + v6.CAT])

    Xtr = v6.design(train, v6.GBM_NUM, v6.CAT)
    Xte = v6.design(test, v6.GBM_NUM, v6.CAT).reindex(columns=Xtr.columns, fill_value=0.0)

    fit_mask = (train.month < "2024-01-01").values
    probe = lgb.LGBMRegressor(**v6.PARAMS)
    probe.fit(Xtr[fit_mask], resid[fit_mask],
              eval_set=[(Xtr[~fit_mask], resid[~fit_mask])], eval_metric="l1",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best = probe.best_iteration_ or v6.PARAMS["n_estimators"]
    gbm = lgb.LGBMRegressor(**{**v6.PARAMS, "n_estimators": best})
    gbm.fit(Xtr, resid)

    train_log = lin.predict(train[v6.LIN + v6.CAT]) + gbm.predict(Xtr)
    smear = float(np.mean(np.exp(y.to_numpy() - train_log)))
    print(f"best_iteration {best}   smear {smear:.5f} "
          f"({100 * (smear - 1):+.2f}% on every prediction)")

    pred_log = lin.predict(test[v6.LIN + v6.CAT]) + gbm.predict(Xte)
    price = test["resale_price"].to_numpy()
    years = test["month"].dt.year.to_numpy()

    for label, pred in (("expm1 (median)", np.expm1(pred_log)),
                        ("x smear (mean)", np.expm1(pred_log) * smear)):
        err = price - pred
        print(f"\n{label}:  MAE S${np.abs(err).mean():,.0f}   bias S${err.mean():+,.0f}")
        for year in (2025, 2026):
            m = years == year
            print(f"  {year}:  MAE S${np.abs(err[m]).mean():,.0f}   "
                  f"bias S${err[m].mean():+,.0f}")


if __name__ == "__main__":
    main()
