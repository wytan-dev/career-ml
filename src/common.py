"""Shared loading, splitting, model building and experiment logging."""
from pathlib import Path
import csv
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold


ROOT = Path(__file__).resolve().parents[1]
DATA = f"{ROOT}/notebooks/data/processed/hdb_clean.parquet"
CUTOFF = pd.Timestamp("2025-01-01")
BAR_MAE = 83_191


def load():
    df = pd.read_parquet(DATA)
    df["month"] = pd.to_datetime(df["month"])
    return df


def split(df):
    return df[df.month < CUTOFF].copy(), df[df.month >= CUTOFF].copy()


def build(num_cols, cat_cols):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([("pre", pre), ("lr", LinearRegression())])


def score(model, train, test, num_cols, cat_cols):
    model.fit(train[num_cols + cat_cols], np.log1p(train["resale_price"]))
    pred_log = model.predict(test[num_cols + cat_cols])
    pred = np.expm1(pred_log)
    mae = mean_absolute_error(test["resale_price"], pred)
    rmse = mean_squared_error(np.log1p(test["resale_price"]), pred_log) ** 0.5
    return mae, rmse, pred, pred_log

def per_year(y_true, pred, months, label=""):
    """MAE and signed bias per calendar year, on exactly the rows passed in.

    Never drops a year: whatever rows went into the pooled score are the rows here.
    """
    y_true = np.asarray(y_true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    years = pd.to_datetime(pd.Series(months)).dt.year.to_numpy()
    assert len(y_true) == len(pred) == len(years), "per_year: length mismatch"
    assert not np.isnan(pred).any(), "per_year: NaN predictions"

    frame = pd.DataFrame({"year": years, "y": y_true, "p": pred})
    frame["abs_err"] = (frame["y"] - frame["p"]).abs()
    frame["bias"] = frame["y"] - frame["p"]

    table = frame.groupby("year").agg(n=("y", "size"),
                                      mae=("abs_err", "mean"),
                                      bias=("bias", "mean"))

    if label:
        print(f"\n{label}")
    print(f"{'year':>6} {'n':>8} {'MAE S$':>10} {'bias S$':>11}")
    for year, r in table.iterrows():
        print(f"{year:>6} {int(r.n):>8,} {r.mae:>10,.0f} {r.bias:>+11,.0f}")
    return table



def log_row(date, model_name, params, metric, value, notes):
    path = ROOT / "experiments.csv"
    if not path.exists() or path.stat().st_size == 0:
        path.write_text("date,model,params,metric_name,metric_value,notes\n")
    with path.open("a", newline="") as f:
        csv.writer(f).writerow([date, model_name, params, metric,
                                round(value, 4) if metric == "RMSE_LOG" else round(value), notes])
        

def target_encode_oof(train, test, col, y, k=15, n_splits=5, seed=0):
    """Out-of-fold smoothed target encoding. `y` must be index-aligned with train.

    Returns (train_enc, test_enc, full_stats, n_unseen_test).
    """
    prior = y.mean()

    def smoothed(stats):
        return (stats["mean"] * stats["count"] + prior * k) / (stats["count"] + k)

    full = smoothed(y.groupby(train[col]).agg(["mean", "count"]))
    mapped = test[col].map(full)
    n_unseen = int(mapped.isna().sum())

    oof = pd.Series(index=train.index, dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, val_idx in kf.split(train):
        stats = smoothed(
            y.iloc[fit_idx].groupby(train.iloc[fit_idx][col]).agg(["mean", "count"])
        )
        oof.iloc[val_idx] = train.iloc[val_idx][col].map(stats)

    return oof.fillna(prior), mapped.fillna(prior), full, n_unseen
   
