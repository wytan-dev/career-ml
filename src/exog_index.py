"""v10 — exogenous time term: the published HDB Resale Price Index.

Internal 4q carry reads 4.7%/yr into 2025-26; the published RPI says the market was
flat (203.7 at 2025Q3 -> 202.5 at 2026Q3). This swap tests whether 2026's -30k bias
is an information limit or an artefact of estimating the trend internally.

Two variants, because publication timing matters:
  lag0  contemporaneous RPI for the sale's own quarter  (upper bound: not knowable yet)
  lag1  the previous quarter's RPI                      (honest: published before the sale)

Source: data.gov.sg dataset d_14f63e595975691e7c24a27ae4c07c79
        "HDB Resale Price Index (1Q2009 = 100), Quarterly"
Save it as data/rpi_quarterly.csv with header: quarter,index

Run from the repo root:  python src/14_exog_index.py
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from common import build, load, log_row, per_year, split, target_encode_oof

SRC = Path(__file__).resolve().parent
RPI_CSV = Path(os.environ.get("RPI_CSV", SRC.parent / "data" / "rpi_quarterly.csv"))
PREV_MAE = 36_972          # v8: internal 4q carry
BASE = ["log_area", "storey_mid", "remaining_lease_years", "street_te"]
LIN = BASE + ["log_rpi"]
CAT = ["town", "flat_type", "flat_model"]
GBM_NUM = BASE


def _load(filename, name):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v6 = _load("time_index.py", "time_index_v6")


def quarter_of(months):
    m = pd.to_datetime(pd.Series(months))
    return m.dt.year.astype(str) + "-Q" + ((m.dt.month - 1) // 3 + 1).astype(str)


def attach_rpi(df, rpi, lag):
    """Map each row to log(RPI/100) for its quarter, optionally lagged by `lag` quarters."""
    q = quarter_of(df["month"])
    keys = []
    for label in q:
        year, qn = label.split("-Q")
        step = int(year) * 4 + (int(qn) - 1) - lag
        keys.append(f"{step // 4}-Q{step % 4 + 1}")
    values = pd.Series(keys).map(rpi)
    missing = int(values.isna().sum())
    assert missing == 0, f"{missing} rows had no RPI for their quarter (lag {lag})"
    return np.log(values.to_numpy() / 100.0), q


def run(df, train, test, rpi, lag, label):
    tr_rpi, _ = attach_rpi(train, rpi, lag)
    te_rpi, _ = attach_rpi(test, rpi, lag)
    assert len(tr_rpi) == len(train) and len(te_rpi) == len(test), "alignment changed row count"

    train = train.assign(log_rpi=tr_rpi)
    test = test.assign(log_rpi=te_rpi)
    y = np.log1p(train["resale_price"])

    lin = build(LIN, CAT)
    lin.fit(train[LIN + CAT], y)
    resid = y - lin.predict(train[LIN + CAT])

    Xtr = v6.design(train, GBM_NUM, CAT)
    Xte = v6.design(test, GBM_NUM, CAT).reindex(columns=Xtr.columns, fill_value=0.0)

    import lightgbm as lgb
    fit_mask = (train.month < "2024-01-01").values
    probe = lgb.LGBMRegressor(**v6.PARAMS)
    probe.fit(Xtr[fit_mask], resid[fit_mask],
              eval_set=[(Xtr[~fit_mask], resid[~fit_mask])], eval_metric="l1",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best = probe.best_iteration_ or v6.PARAMS["n_estimators"]

    gbm = lgb.LGBMRegressor(**{**v6.PARAMS, "n_estimators": best})
    gbm.fit(Xtr, resid)

    pred = np.expm1(lin.predict(test[LIN + CAT]) + gbm.predict(Xte))
    price = test["resale_price"].to_numpy()
    mae = float(np.mean(np.abs(price - pred)))
    bias = float(np.mean(price - pred))

    print(f"\n{label}   best_iter {best}   MAE S${mae:,.0f}   "
          f"({100 * (mae - PREV_MAE) / PREV_MAE:+.1f}% vs v8 36,972)   bias S${bias:+,.0f}")
    per_year(price, pred, test["month"], label=f"per-year, {label}")
    log_row(pd.Timestamp.now().date().isoformat(), f"exog_rpi_{label}",
            f"published HDB RPI as time term ({label}), no internal index",
            "MAE_SGD", mae,
            f"{100 * (mae - PREV_MAE) / PREV_MAE:+.1f}% vs v8 36,972; bias {bias:+,.0f}")
    return mae, bias


def main():
    rpi = pd.read_csv(RPI_CSV, index_col=0)["index"]
    rpi.index = rpi.index.astype(str).str.upper().str.replace(" ", "-", regex=False)
    print(f"RPI {rpi.index.min()} .. {rpi.index.max()}  ({len(rpi)} quarters)  "
          f"latest {rpi.iloc[-1]}")

    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)

    y = np.log1p(train["resale_price"])
    tr_te, te_te, _, _ = target_encode_oof(train, test, "street_name", y, k=15)
    train = train.assign(street_te=tr_te)
    test = test.assign(street_te=te_te)

    print(f"train {len(train):,}   test {len(test):,}")
    print(f"internal 4q carry read 4.7%/yr; published RPI 2025Q3->2026Q3 moved "
          f"{100 * (rpi.get('2026-Q3', np.nan) / rpi.get('2025-Q3', np.nan) - 1):+.1f}%")

    run(df, train, test, rpi, lag=1, label="lag1")

    # Anything whose own quarter has no published RPI cannot use a contemporaneous index
    # at all - that gap is the publication lag, and it is why lag1 is the honest variant.
    q_all = quarter_of(df["month"])
    unpublished = q_all[~q_all.isin(rpi.index)]
    if len(unpublished):
        counts = unpublished.value_counts().sort_index()
        print(f"\nquarters with no published RPI yet: {counts.to_dict()} "
              f"({len(unpublished):,} rows; a lag0 variant is impossible for these)")


if __name__ == "__main__":
    main()
