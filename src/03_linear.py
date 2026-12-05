"""This file is the implementation of linear regression baseline on log price."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(f"{ROOT}/notebooks/data/processed/hdb_clean.parquet")   # adjust if you moved it
df["month"] = pd.to_datetime(df["month"])

train = df[df.month <  "2025-01-01"].copy()
test  = df[df.month >= "2025-01-01"].copy()

num = ["floor_area_sqm", "storey_mid", "remaining_lease_years", "year"]
cat = ["town", "flat_type"]
print(len(train), len(test), train[num+cat].isna().sum().sum())

pre = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
])

model = Pipeline([("pre", pre), ("lr", LinearRegression())])

y_train = np.log1p(train["resale_price"])
model.fit(train[num + cat], y_train)

pred_log = model.predict(test[num + cat])
pred_sgd = np.expm1(pred_log)


mae = mean_absolute_error(test["resale_price"], pred_sgd)
rmse_log = mean_squared_error(np.log1p(test["resale_price"]), pred_log) ** 0.5

print(f"linear   MAE S${mae:,.0f}   RMSE(log) {rmse_log:.4f}")
print(f"bar B1r  MAE S$83,191")
print(f"delta    {100*(83191-mae)/83191:+.1f}% vs bar")
print(f"bias     mean actual {test.resale_price.mean():,.0f} vs predicted {pred_sgd.mean():,.0f}")


for feats_num in [num, [c for c in num if c != "year"]]:
    pre_x = ColumnTransformer([
        ("num", StandardScaler(), feats_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    m = Pipeline([("pre", pre_x), ("lr", LinearRegression())])
    m.fit(train[feats_num + cat], np.log1p(train.resale_price))
    p = np.expm1(m.predict(test[feats_num + cat]))
    print(f"{'with year' if 'year' in feats_num else 'no year':10s} MAE S${mean_absolute_error(test.resale_price, p):,.0f}")


names = model.named_steps["pre"].get_feature_names_out()
coefs = pd.Series(model.named_steps["lr"].coef_, index=names).sort_values()

print(coefs.head(6))   # largest negative effects
print(coefs.tail(6))   # largest positive effects
print((np.exp(coefs) - 1).sort_values().round(3).tail(6))   # as % effect


resid = test.resale_price - pd.Series(pred_sgd, index=test.index)
print(resid.groupby(test.month.dt.year).agg(["mean","median","count"]).round(0))
print("MAE by year:", resid.abs().groupby(test.month.dt.year).mean().round(0))

tr = df[df.month <  "2024-01-01"]
va = df[(df.month >= "2024-01-01") & (df.month < "2025-01-01")]
# fit on tr, score on va — one full year of pure extrapolation


err = test.assign(pred=pred_sgd, err=resid)
print(err.nlargest(5, "err")[["town","flat_type","floor_area_sqm","storey_range","resale_price","pred"]])
print(err.nsmallest(5, "err")[["town","flat_type","floor_area_sqm","storey_range","resale_price","pred"]])
print(err.groupby("flat_type").err.mean().round(0).sort_values())

cols = ["town","flat_type","floor_area_sqm","remaining_lease_years","lease_commence_date","resale_price"]
print(df.loc[[226363, 227854, 227855, 227858, 224616], cols])


cols = ["town","street_name","block","flat_model","flat_type","floor_area_sqm",
        "remaining_lease_years","resale_price","pred"]
print(err.loc[[226363, 227854, 227855, 227858, 224616], cols])

street_med = df.groupby(["town","street_name"]).resale_price.median()
spread = street_med.groupby(level=0).agg(["min","max","count"])
spread["ratio"] = (spread["max"] / spread["min"]).round(2)
print(spread[spread["count"] >= 5].sort_values("ratio", ascending=False).head(10))


df["psm"] = df.resale_price / df.floor_area_sqm
psm = df.groupby(["town","street_name"]).psm.median()
t = psm.groupby(level=0).agg(["min","max","count"])
t["ratio"] = (t["max"]/t["min"]).round(2)
print(t[t["count"] >= 4].sort_values("ratio", ascending=False).head(10))
