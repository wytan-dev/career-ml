"""v7 — validate the time index on a 2024 holdout.

Train on everything before 2024, score 2024 only. Four time terms:
  linear year  |  carry-forward quarterly index with a 4q / 8q / 12q growth window

Why 2024: it is a year whose answer we can see, so it separates "the index
carries real signal" from "the index was tuned to 2025-26".

Run from the repo root:  python src/10_index_holdout.py
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import load, log_row

NUM = ["log_area", "storey_mid", "remaining_lease_years"]
CAT = ["town", "flat_type", "flat_model"]
HOLDOUT_YEAR = 2024
LOG = True          # set False to print without touching experiments.csv


def prep(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the columns every variant shares."""
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["month"]):
        df["month"] = pd.to_datetime(df["month"])
    df["log_area"] = np.log(df["floor_area_sqm"])
    df["year"] = df["month"].dt.year
    df["quarter"] = df["month"].dt.to_period("Q")
    return df


def index_parts(train: pd.DataFrame, window: int):
    """Level + growth rate of the quarterly median log price, train only."""
    y = np.log1p(train["resale_price"])
    med = y.groupby(train["quarter"]).median().sort_index()
    growth = med.diff().dropna().tail(window).mean()
    return med, growth


def apply_index(train, test, window):
    """Index values for both splits, with no quarter seeing its own level.

    train rows get the level from 4 quarters earlier (a lag);
    test rows carry the last train level forward one step per quarter.
    """
    med, growth = index_parts(train, window)
    train_idx = train["quarter"].map(med.shift(4)).fillna(med.iloc[0]).to_numpy()

    last_q, last_v = med.index[-1], med.iloc[-1]

    def carry(q):
        steps = (q.year - last_q.year) * 4 + (q.quarter - last_q.quarter)
        return last_v + growth * max(steps, 1)

    test_idx = test["quarter"].map(carry).to_numpy()
    return train_idx, test_idx, growth


def make_model(numeric):
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return Pipeline([("pre", pre), ("lr", LinearRegression())])


def run_variant(df, label, window=None, with_year=False):
    """Fit one time term on <HOLDOUT_YEAR rows, score the holdout year."""
    train = df[df["year"] < HOLDOUT_YEAR]
    test = df[df["year"] == HOLDOUT_YEAR]

    numeric = NUM + (["year"] if with_year else [])
    cols = numeric + CAT
    model = make_model(numeric)

    y_train = np.log1p(train["resale_price"])
    price = test["resale_price"].to_numpy()

    if window is None:                      # linear year
        model.fit(train[cols], y_train)
        pred_log = model.predict(test[cols])
        growth = np.nan
    else:                                   # carry-forward index
        tr_idx, te_idx, growth = apply_index(train, test, window)
        model.fit(train[cols], y_train - tr_idx)
        pred_log = model.predict(test[cols]) + te_idx

    pred = np.expm1(pred_log)
    mae = float(np.mean(np.abs(price - pred)))
    bias = float(np.mean(price - pred))
    rmse_log = float(np.sqrt(np.mean((np.log1p(price) - pred_log) ** 2)))

    print(f"{label:<22} MAE S${mae:>8,.0f}   bias S${bias:>+8,.0f}   "
          f"RMSE(log) {rmse_log:.4f}"
          + ("" if np.isnan(growth) else f"   growth {growth * 4 * 100:+.2f}%/yr"))

    if LOG:
        log_row(dt.date.today().isoformat(), f"holdout_{label}",
                f"2024 holdout, features {numeric} + {CAT}",
                "MAE_SGD", round(mae, 0),
                f"bias {bias:+,.0f}; growth window {window}q")
    return mae, bias


def main():
    df = prep(load())
    train = df[df["year"] < HOLDOUT_YEAR]
    test = df[df["year"] == HOLDOUT_YEAR]
    print(f"train <{HOLDOUT_YEAR}: {len(train):,} rows   "
          f"holdout {HOLDOUT_YEAR}: {len(test):,} rows")
    print(f"train quarters {train['quarter'].nunique()}   "
          f"holdout quarters {test['quarter'].nunique()}\n")

    print(f"{'variant':<22} {'2024 holdout error'}")
    print("-" * 78)
    for window in (4, 8, 12):
        run_variant(df, f"index {window}q", window=window)
    run_variant(df, "linear year", with_year=True)


if __name__ == "__main__":
    main()

