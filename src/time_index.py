"""v6 - quarterly carry-forward price index replaces the linear year term."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

from common import load, split, build, target_encode_oof, log_row

BASE = ["log_area", "storey_mid", "remaining_lease_years", "street_te"]
LIN = BASE + ["idx"]
CAT = ["town", "flat_type", "flat_model"]
GBM_NUM = BASE                      # tree sees neither year nor idx
V5B_MAE = 39_952
PARAMS = dict(n_estimators=4000, learning_rate=0.03, num_leaves=63,
              min_child_samples=40, subsample=0.9, subsample_freq=1,
              colsample_bytree=0.8, random_state=0, verbose=-1)


def design(d, num, cat):
    return pd.concat([d[num].reset_index(drop=True),
                      pd.get_dummies(d[cat], dtype=float).reset_index(drop=True)], axis=1)


def build_index(train):
    """Median log price per quarter, shifted 4 quarters so no row sees its own quarter."""
    tmp = pd.DataFrame({
        "q": train["month"].dt.to_period("Q"),
        "y": np.log1p(train["resale_price"]),
    })
    med = tmp.groupby("q")["y"].median()
    lagged = med.shift(4).bfill()
    growth = lagged.diff().dropna().tail(3).mean()
    return lagged, growth


def attach_index(df, lagged, growth):
    last_q, last_v = lagged.index[-1], lagged.iloc[-1]
    vals = []
    for p in df["month"].dt.to_period("Q"):
        if p <= last_q:
            vals.append(lagged.loc[p])
        else:
            vals.append(last_v + growth * (p - last_q).n)
    return pd.Series(vals, index=df.index)


def main():
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)

    y = np.log1p(train["resale_price"])
    tr_te, te_te, _, _ = target_encode_oof(train, test, "street_name", y, k=15)
    train = train.assign(street_te=tr_te)
    test = test.assign(street_te=te_te)

    lagged, growth = build_index(train)
    train = train.assign(idx=attach_index(train, lagged, growth))
    test = test.assign(idx=attach_index(test, lagged, growth))

    print("index tail (train quarters, 4q lag):")
    print(lagged.tail(4).round(3))
    print(f"quarterly growth used for carry-forward: {growth:+.4f} "
          f"({100*(np.exp(growth)-1):+.2f}%/quarter, {100*(np.exp(4*growth)-1):+.1f}%/yr)")
    print(f"idx range train {train.idx.min():.2f}-{train.idx.max():.2f}  "
          f"test {test.idx.min():.2f}-{test.idx.max():.2f}")

    lin = build(LIN, CAT)
    lin.fit(train[LIN + CAT], y)
    resid = y - lin.predict(train[LIN + CAT])

    mae_lin = mean_absolute_error(test.resale_price, np.expm1(lin.predict(test[LIN + CAT])))
    print(f"\nlinear with idx only MAE S${mae_lin:,.0f}")

    Xtr = design(train, GBM_NUM, CAT)
    Xte = design(test, GBM_NUM, CAT).reindex(columns=Xtr.columns, fill_value=0.0)

    fit_mask = (train.month < "2024-01-01").values
    probe = lgb.LGBMRegressor(**PARAMS)
    probe.fit(Xtr[fit_mask], resid[fit_mask],
              eval_set=[(Xtr[~fit_mask], resid[~fit_mask])], eval_metric="l1",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best = probe.best_iteration_ or PARAMS["n_estimators"]

    gbm = lgb.LGBMRegressor(**{**PARAMS, "n_estimators": best})
    gbm.fit(Xtr, resid)

    pred = np.expm1(lin.predict(test[LIN + CAT]) + gbm.predict(Xte))
    mae = mean_absolute_error(test.resale_price, pred)
    resid_te = test.resale_price - pd.Series(pred, index=test.index)

    print(f"best_iteration {best}")
    print(f"\nv5b residual       S${V5B_MAE:,}   per-year bias "
          f"{{2025: +741, 2026: -37477}}")
    print(f"v6 index           S${mae:,.0f}   ({100*(mae-V5B_MAE)/V5B_MAE:+.1f}% vs v5b)")
    print(f"v6 MAE by year:    {resid_te.abs().groupby(test.month.dt.year).mean().round(0).to_dict()}")
    print(f"v6 mean error:     {resid_te.groupby(test.month.dt.year).mean().round(0).to_dict()}")

    log_row("2026-12-09", "lgbm_time_index",
            "linear(idx carry-forward, 4q lag) + LGBM residuals", "MAE_SGD", mae, f"{100*(mae-V5B_MAE)/V5B_MAE:+.1f}% vs v5b 39,952")

if __name__ == "__main__":
    main()
