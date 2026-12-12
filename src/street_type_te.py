"""v9 — street x flat_type composite out-of-fold key, with hierarchical fallback.

Street alone left a 2.0-2.7x within-town spread because one linear street term
cannot say "cheap for its town AND expensive for its flat type". This encoding keys
on (street_name, flat_type) and shrinks each cell toward its street, which is itself
shrunk toward its town, which is shrunk toward the global prior.

Everything is fit inside each fold (never on the full frame), min-count cells fall
back to the street level, and the time term is untouched at 4q so the delta is
attributable to the encoding alone.

Run from the repo root:  python src/13_street_type_te.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from common import build, load, log_row, per_year, split

SRC = Path(__file__).resolve().parent
K_STREET = 15        # shrinkage for a street toward its town
K_CELL = 15          # shrinkage for a cell toward its street
MIN_CELL = 30        # below this a cell is not trusted; use the street level
N_FOLDS = 5
PREV_MAE = 36_972    # v8, 4q index, street_te


def _load(filename, name):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v6 = _load("time_index.py", "time_index_v6")
v8 = _load("index_4q.py", "index_4q_v8")

BASE = ["log_area", "storey_mid", "remaining_lease_years", "composite_te"]
LIN = BASE + ["idx"]
CAT = ["town", "flat_type", "flat_model"]


def _smooth(mean, count, prior, k):
    return (mean * count + prior * k) / (count + k)


def fit_levels(frame, y, k_street=K_STREET, k_cell=K_CELL, min_cell=MIN_CELL):
    """Fit the hierarchy on whatever rows are passed in (a fold, or all of train)."""
    prior = float(y.mean())

    town_stats = y.groupby(frame["town"]).agg(["mean", "count"])
    town_enc = _smooth(town_stats["mean"], town_stats["count"], prior, k_street)

    street_stats = y.groupby(frame["street_name"]).agg(["mean", "count"])
    street_town = frame.groupby("street_name")["town"].first()
    street_prior = street_town.map(town_enc).fillna(prior)
    street_enc = _smooth(street_stats["mean"], street_stats["count"], street_prior, k_street)

    cell = pd.DataFrame({"street_name": frame["street_name"].to_numpy(),
                         "flat_type": frame["flat_type"].to_numpy(),
                         "y": y.to_numpy()})
    cell_stats = cell.groupby(["street_name", "flat_type"])["y"].agg(["mean", "count"])
    cell_prior = cell_stats.index.get_level_values("street_name").map(street_enc)
    cell_enc = _smooth(cell_stats["mean"], cell_stats["count"], cell_prior.fillna(prior), k_cell)
    thin = cell_stats["count"] < min_cell
    cell_enc = cell_enc.where(~thin, cell_prior)

    return {
        "prior": prior,
        "town": town_enc,
        "street": street_enc,
        "cell": cell_enc,
        "cell_trusted": ~thin,          # values fall back to street, but the label must say so
        "thin_cells": int(thin.sum()),
        "cells": int(len(cell_stats)),
    }


def apply_levels(levels, frame):
    """Map rows through the hierarchy, recording which level answered."""
    key = pd.MultiIndex.from_arrays([frame["street_name"], frame["flat_type"]])
    trusted = levels["cell_trusted"].reindex(key).fillna(False).to_numpy(dtype=bool)
    out = np.where(trusted, levels["cell"].reindex(key).to_numpy(), np.nan)
    level_used = np.where(trusted, "cell", "street")

    street_vals = frame["street_name"].map(levels["street"]).to_numpy()
    out = np.where(pd.notna(out), out, street_vals)
    level_used = np.where(pd.notna(out), level_used, "town")

    town_vals = frame["town"].map(levels["town"]).to_numpy()
    out = np.where(pd.notna(out), out, town_vals)
    level_used = np.where(pd.notna(out), level_used, "prior")

    return pd.Series(pd.Series(out).fillna(levels["prior"]).to_numpy(), index=frame.index), level_used


def composite_oof(train, test, y, k_street=K_STREET, k_cell=K_CELL, min_cell=MIN_CELL, seed=0):
    """Out-of-fold encoding for train, full-train encoding for test."""
    oof = pd.Series(index=train.index, dtype=float)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fit_idx, val_idx in kf.split(train):
        levels = fit_levels(train.iloc[fit_idx], y.iloc[fit_idx], k_street, k_cell, min_cell)
        oof.iloc[val_idx] = apply_levels(levels, train.iloc[val_idx])[0]

    full = fit_levels(train, y, k_street, k_cell, min_cell)
    test_enc, level_used = apply_levels(full, test)
    return oof.fillna(y.mean()), test_enc, full, level_used


def main():
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])
    train, test = split(df)
    y = np.log1p(train["resale_price"])

    tr_enc, te_enc, levels, level_used = composite_oof(train, test, y)
    train = train.assign(composite_te=tr_enc)
    test = test.assign(composite_te=te_enc)

    print(f"cells {levels['cells']:,}   thin (<{MIN_CELL} rows) {levels['thin_cells']:,}   "
          f"k_street {K_STREET}  k_cell {K_CELL}")
    share = pd.Series(level_used).value_counts(normalize=True).round(3).to_dict()
    print(f"test rows answered by level: {share}")
    print(f"composite_te range train {train.composite_te.min():.2f}-{train.composite_te.max():.2f}  "
          f"test {test.composite_te.min():.2f}-{test.composite_te.max():.2f}")

    lagged, growth = v8.build_index(train, v8.WINDOW)
    train = train.assign(idx=v6.attach_index(train, lagged, growth))
    test = test.assign(idx=v6.attach_index(test, lagged, growth))

    lin = build(LIN, CAT)
    lin.fit(train[LIN + CAT], y)
    resid = y - lin.predict(train[LIN + CAT])

    Xtr = v6.design(train, BASE, CAT)
    Xte = v6.design(test, BASE, CAT).reindex(columns=Xtr.columns, fill_value=0.0)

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
    mae = float(np.mean(np.abs(test.resale_price.to_numpy() - pred)))
    bias = float(np.mean(test.resale_price.to_numpy() - pred))

    print(f"best_iteration {best}")
    print(f"\nv9 composite   S${mae:,.0f}   ({100 * (mae - PREV_MAE) / PREV_MAE:+.1f}% vs v8 36,972)   "
          f"bias S${bias:+,.0f}")
    per_year(test.resale_price, pred, test["month"], label="per-year, 2025-26 test")

    log_row(pd.Timestamp.now().date().isoformat(), "composite_street_type_te",
            f"street x flat_type OOF (k_cell {K_CELL}, min {MIN_CELL}) -> street -> town",
            "MAE_SGD", mae,
            f"{100 * (mae - PREV_MAE) / PREV_MAE:+.1f}% vs v8 36,972; bias {bias:+,.0f}")


if __name__ == "__main__":
    main()
