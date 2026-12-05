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

rows = [
    ("2026-12-05", "baseline_0_constant", "median(train), constant", "MAE_SGD", round(mae0), "floor baseline"),
    ("2026-12-05", "baseline_1_lookup",   "median by town x flat_type, fallback town->overall", "MAE_SGD", round(mae1), f"beats B0 by {100*(mae0-mae1)/mae0:.1f}%; under-predicts on 2025-26 drift"),
]
with open("experiments.csv", "a") as f:
    for r in rows:
        f.write(",".join(str(x) for x in r) + "\n")
print("appended 2 rows")
