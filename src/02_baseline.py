from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]   # project root, wherever you run from
print("project root:", ROOT)

df = pd.read_parquet(f"{ROOT}/notebooks/data/processed/hdb_clean.parquet")
df["month"] = pd.to_datetime(df["month"])

cutoff = pd.Timestamp("2025-01-01")
train = df[df["month"] < cutoff].copy()
test = df[df["month"] >= cutoff].copy()

print(f"train {len(train):,} rows  ({train.month.min():%Y-%m} to {train.month.max():%Y-%m})")
print(f"test  {len(test):,} rows  ({test.month.min():%Y-%m} to {test.month.max():%Y-%m})")
print(f"test share {len(test)/len(df):.1%}")

const = train["resale_price"].median()
pred0 = np.full(len(test), const)
mae0 = mean_absolute_error(test["resale_price"], pred0)

print(f"\nB0  constant median S${const:,.0f}")
print(f"    MAE S${mae0:,.0f}")

# middle price per (town, flat_type) in the TRAINING data only
by_combo = train.groupby(["town", "flat_type"])["resale_price"].median()
by_town  = train.groupby("town")["resale_price"].median()
overall  = train["resale_price"].median()

fallbacks = {"combo": 0, "town": 0, "overall": 0}

def predict_row(row):
    combo = (row["town"], row["flat_type"])
    if combo in by_combo.index:
        fallbacks["combo"] += 1
        return by_combo[combo]
    if row["town"] in by_town.index:
        fallbacks["town"] += 1
        return by_town[row["town"]]
    fallbacks["overall"] += 1
    return overall

pred1 = test.apply(predict_row, axis=1)
mae1 = mean_absolute_error(test["resale_price"], pred1)

print(f"\nB1  town x flat_type lookup")
print(f"    MAE S${mae1:,.0f}")
print(f"    improvement over B0: {100*(mae0-mae1)/mae0:.1f}%")
print(f"    rows answered by: {fallbacks}")


print("mean actual:", round(test.resale_price.mean()),
      " mean predicted:", round(pred1.mean()),
      " gap:", round(test.resale_price.mean() - pred1.mean()))

test = test.assign(pred=pred1.values, err=(test.resale_price - pred1.values))
print(test.groupby(test.month.dt.year)["err"].agg(["mean","count"]).round(0))

recent = train[train.month >= "2024-01-01"]        # last 12 months only

by_combo_r  = recent.groupby(["town","flat_type"]).resale_price.median()
by_town_r   = recent.groupby("town").resale_price.median()
overall_r   = recent.resale_price.median()

def predict_recent(row):
    k = (row["town"], row["flat_type"])
    if k in by_combo_r.index:       return by_combo_r[k]
    if row["town"] in by_town_r.index: return by_town_r[row["town"]]
    return overall_r

pred1r = test.apply(predict_recent, axis=1)
mae1r  = mean_absolute_error(test.resale_price, pred1r)

print(f"B1  all years (2017-24): MAE S${mae1:,.0f}")
print(f"B1r last 12 months only: MAE S${mae1r:,.0f}   ({100*(mae1-mae1r)/mae1:+.1f}%)")
print("mean predicted:", round(pred1r.mean()), " vs actual:", round(test.resale_price.mean()))

for months_back in [3, 6, 12]:

    start = pd.Timestamp("2025-01-01") - pd.DateOffset(months=months_back)
    w = train[train.month >= start]
    bc = w.groupby(["town","flat_type"]).resale_price.median()
    bt = w.groupby("town").resale_price.median()
    ov = w.resale_price.median()
    def f(row, bc=bc, bt=bt, ov=ov):
        k = (row["town"], row["flat_type"])
        return bc[k] if k in bc.index else (bt[row["town"]] if row["town"] in bt.index else ov)
    m = mean_absolute_error(test.resale_price, test.apply(f, axis=1))
    print(f"{months_back:>2}m  MAE S${m:,.0f}")
