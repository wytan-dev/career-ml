"""v8 — freeze the 4q growth window into the production index config.

The 2024 holdout picked a 4-quarter window, but time_index.py hardcodes
tail(3), so the decision was never written into the code. This script re-runs the
same v6 pipeline with WINDOW = 4, prints per-year MAE and bias, and logs one row.
time_index.py stays frozen; everything else is imported from it.

Run from the repo root:  python src/index_4q.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from common import load, split, target_encode_oof, log_row, per_year

SRC = Path(__file__).resolve().parent
WINDOW = 4          # frozen by the 2024 holdout (10_index_holdout.py)
V5B_MAE = 39_952


def _load(filename, name):
    """Import a numbered script as a module (their names aren't valid identifiers)."""
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v6 = _load("time_index.py", "time_index_v6")


def build_index(train, window=WINDOW):
    """Quarterly median log price, lagged 4 quarters; growth from the last `window` steps."""
    tmp = pd.DataFrame({
        "q": train["month"].dt.to_period("Q"),
        "y": np.log1p(train["resale_price"]),
    })
    med = tmp.groupby("q")["y"].median()
    lagged = med.shift(4).bfill()
    growth = lagged.diff().dropna().tail(window).mean()
    return lagged, growth


def main():
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)

    y = np.log1p(train["resale_price"])
    tr_te, te_te, _, _ = target_encode_oof(train, test, "street_name", y, k=15)
    train = train.assign(street_te=tr_te)
    test = test.assign(street_te=te_te)

    lagged, growth = build_index(train, WINDOW)
    train = train.assign(idx=v6.attach_index(train, lagged, growth))
    test = test.assign(idx=v6.attach_index(test, lagged, growth))
    print(f"window {WINDOW}q   quarterly growth {growth:+.4f} "
          f"({100 * (np.exp(4 * growth) - 1):+.1f}%/yr)   "
          f"idx test {test.idx.min():.2f}-{test.idx.max():.2f}")

    from common import build
    lin = build(v6.LIN, v6.CAT)
    lin.fit(train[v6.LIN + v6.CAT], y)
    resid = y - lin.predict(train[v6.LIN + v6.CAT])

    Xtr = v6.design(train, v6.GBM_NUM, v6.CAT)
    Xte = v6.design(test, v6.GBM_NUM, v6.CAT).reindex(columns=Xtr.columns, fill_value=0.0)

    fit_mask = (train.month < "2024-01-01").values
    import lightgbm as lgb
    probe = lgb.LGBMRegressor(**v6.PARAMS)
    probe.fit(Xtr[fit_mask], resid[fit_mask],
              eval_set=[(Xtr[~fit_mask], resid[~fit_mask])], eval_metric="l1",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best = probe.best_iteration_ or v6.PARAMS["n_estimators"]

    gbm = lgb.LGBMRegressor(**{**v6.PARAMS, "n_estimators": best})
    gbm.fit(Xtr, resid)

    pred = np.expm1(lin.predict(test[v6.LIN + v6.CAT]) + gbm.predict(Xte))
    mae = mean_absolute_error(test.resale_price, pred)
    bias = float(np.mean(test.resale_price.to_numpy() - pred))

    print(f"best_iteration {best}")
    print(f"\nv8 index {WINDOW}q   S${mae:,.0f}   ({100 * (mae - V5B_MAE) / V5B_MAE:+.1f}% vs v5b)   "
          f"bias S${bias:+,.0f}")
    per_year(test.resale_price, pred, test["month"], label="per-year, 2025-26 test")

    log_row(pd.Timestamp.now().date().isoformat(), f"lgbm_index_{WINDOW}q",
            f"linear(idx carry-forward, {WINDOW}q growth) + LGBM residuals",
            "MAE_SGD", mae,
            f"{100 * (mae - V5B_MAE) / V5B_MAE:+.1f}% vs v5b 39,952; bias {bias:+,.0f}")


if __name__ == "__main__":
    main()
