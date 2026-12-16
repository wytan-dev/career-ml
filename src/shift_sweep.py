"""v12 — does the anchor have to be a year old?

v8 shifts the quarterly median four quarters back so no training row can see its own
quarter. Safe, but it means every prediction starts from a price level that is already
a year stale and then extrapolates with a growth rate read from the year before that.

A sale in quarter Q only needs the median of Q-1, which is fully observed before Q
begins. This sweeps the shift over 4, 2 and 1 on the same 2025-26 test split.

Control: shift 4 must reproduce 36,972, or this reimplementation has diverged.

Run from the repo root:  python src/shift_sweep.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from common import build, load, log_row, per_year, target_encode_oof

SRC = Path(__file__).resolve().parent
SHIFTS = (4, 2, 1)
V8_MAE = 36_972
REQUIRED = ("build_index", "attach_index", "design", "PARAMS", "LIN", "CAT", "GBM_NUM")


def load_frozen():
    for path in sorted(SRC.glob("*.py")):
        if path.name in ("common.py", Path(__file__).name):
            continue
        text = path.read_text(errors="ignore")
        if "def build_index" not in text or "def attach_index" not in text:
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"frozen_{path.stem}", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
        except Exception:
            continue
        if all(hasattr(mod, n) for n in REQUIRED):
            print(f"frozen config loaded from {path.name}")
            return mod
    raise SystemExit("No module in src/ exposes " + ", ".join(REQUIRED))


def build_index(train, shift):
    tmp = pd.DataFrame({"q": train["month"].dt.to_period("Q"),
                        "y": np.log1p(train["resale_price"])})
    med = tmp.groupby("q")["y"].median()
    lagged = med.shift(shift).bfill()
    growth = lagged.diff().dropna().tail(4).mean()
    return lagged, growth


def attach_index(df, lagged, growth):
    last_q, last_v = lagged.index[-1], lagged.iloc[-1]
    vals = []
    for p in df["month"].dt.to_period("Q"):
        vals.append(lagged.loc[p] if p <= last_q else last_v + growth * (p - last_q).n)
    return pd.Series(vals, index=df.index)


def run(train, test, frozen, lgb, shift):
    y = np.log1p(train["resale_price"])
    lagged, growth = build_index(train, shift)
    train = train.assign(idx=attach_index(train, lagged, growth))
    test = test.assign(idx=attach_index(test, lagged, growth))

    lin = build(frozen.LIN, frozen.CAT)
    lin.fit(train[frozen.LIN + frozen.CAT], y)
    resid = y - lin.predict(train[frozen.LIN + frozen.CAT])

    Xtr = frozen.design(train, frozen.GBM_NUM, frozen.CAT)
    Xte = frozen.design(test, frozen.GBM_NUM, frozen.CAT).reindex(columns=Xtr.columns,
                                                                  fill_value=0.0)

    fit_mask = (train["month"] < "2024-01-01").values
    probe = lgb.LGBMRegressor(**frozen.PARAMS)
    probe.fit(Xtr[fit_mask], resid[fit_mask], eval_set=[(Xtr[~fit_mask], resid[~fit_mask])],
              eval_metric="l1", callbacks=[lgb.early_stopping(100, verbose=False)])
    best = probe.best_iteration_ or frozen.PARAMS["n_estimators"]

    gbm = lgb.LGBMRegressor(**{**frozen.PARAMS, "n_estimators": best})
    gbm.fit(Xtr, resid)

    pred = np.expm1(lin.predict(test[frozen.LIN + frozen.CAT]) + gbm.predict(Xte))
    price = test["resale_price"].to_numpy()
    mae = float(np.mean(np.abs(price - pred)))
    bias = float(np.mean(price - pred))
    print(f"\nshift {shift}   MAE S${mae:,.0f}   ({100 * (mae - V8_MAE) / V8_MAE:+.1f}% vs v8 "
          f"36,972)   bias S${bias:+,.0f}   best_iter {best}   "
          f"growth read {100 * (np.exp(4 * growth) - 1):+.1f}%/yr")
    per_year(price, pred, test["month"], label=f"per-year, shift {shift}")
    log_row(pd.Timestamp.now().date().isoformat(), f"shift_{shift}",
            f"quarterly median shifted {shift}q, otherwise frozen v8",
            "MAE_SGD", mae, f"bias {bias:+,.0f}; vs v8 36,972 {100 * (mae - V8_MAE) / V8_MAE:+.1f}%")
    return mae


def main():
    import lightgbm as lgb

    frozen = load_frozen()
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train = df[df["month"] < "2025-01-01"].copy()
    test = df[df["month"] >= "2025-01-01"].copy()

    y = np.log1p(train["resale_price"])
    tr_te, te_te, _, _ = target_encode_oof(train, test, "street_name", y, k=15)
    train["street_te"] = tr_te
    test["street_te"] = te_te

    print(f"train {len(train):,}   test {len(test):,}")
    for shift in SHIFTS:
        run(train.copy(), test.copy(), frozen, lgb, shift)


if __name__ == "__main__":
    main()
