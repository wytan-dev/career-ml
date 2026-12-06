"""Linear regression baseline on log price — HDB resale, train <2025 / test 2025-26."""
from pathlib import Path
import csv
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks" / "data" / "processed" / "hdb_clean.parquet"
BAR_MAE = 83_191          # recency lookup baseline (B1r, 12m)
CUTOFF = pd.Timestamp("2025-01-01")

NUM = ["floor_area_sqm", "storey_mid", "remaining_lease_years", "year"]
CAT = ["town", "flat_type"]


def build(feats_num):
    pre = ColumnTransformer([
        ("num", StandardScaler(), feats_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return Pipeline([("pre", pre), ("lr", LinearRegression())])


def score(model, train, test, feats):
    model.fit(train[feats + CAT], np.log1p(train["resale_price"]))
    pred_log = model.predict(test[feats + CAT])
    pred = np.expm1(pred_log)
    mae = mean_absolute_error(test["resale_price"], pred)
    rmse_log = mean_squared_error(np.log1p(test["resale_price"]), pred_log) ** 0.5
    return mae, rmse_log, pred, pred_log


def log_row(date, model_name, params, metric, value, notes):
    path = ROOT / "experiments.csv"
    if not path.exists() or path.stat().st_size == 0:
        path.write_text("date,model,params,metric_name,metric_value,notes\n")
    with path.open("a", newline="") as f:
        csv.writer(f).writerow([date, model_name, params, metric,
                                round(value, 4) if metric == "RMSE_LOG" else round(value), notes])


def main():
    df = pd.read_parquet(DATA)
    df["month"] = pd.to_datetime(df["month"])

    train = df[df.month < CUTOFF].copy()
    test = df[df.month >= CUTOFF].copy()
    print(f"train {len(train):,}  test {len(test):,}  "
          f"missing {train[NUM+CAT].isna().sum().sum()}")

    # ---- main model ----
    model = build(NUM)
    mae, rmse_log, pred, pred_log = score(model, train, test, NUM)
    print(f"\nlinear   MAE S${mae:,.0f}   RMSE(log) {rmse_log:.4f}")
    print(f"bar B1r  MAE S${BAR_MAE:,}")
    print(f"delta    {100*(BAR_MAE-mae)/BAR_MAE:+.1f}% vs bar")
    print(f"bias     actual {test.resale_price.mean():,.0f} vs predicted {pred.mean():,.0f}")

    log_row("2026-12-05", "linreg_log_year",
            "log target; 4 numeric scaled + one-hot town,flat_type; year included",
            "MAE_SGD", mae, f"+{100*(BAR_MAE-mae)/BAR_MAE:.1f}% vs B1r bar")
    log_row("2026-12-05", "linreg_log_year", "same as above", "RMSE_LOG", rmse_log,
            f"~{100*(np.exp(rmse_log)-1):.1f}% relative error")

    # ---- ablation: does year matter? ----
    for feats in (NUM, [c for c in NUM if c != "year"]):
        m2 = build(feats)
        mae2, _, _, _ = score(m2, train, test, feats)
        tag = "with  year" if "year" in feats else "no    year"
        print(f"{tag}  MAE S${mae2:,.0f}")
        log_row("2026-12-05", f"linreg_log_{'year' if 'year' in feats else 'noyear'}",
                "ablation of year", "MAE_SGD", mae2,
                "time sets the level" if "year" in feats else "no time term → stale level")

    # ---- extrapolation check: train <2024, score on 2024 ----
    tr = df[df.month < pd.Timestamp("2024-01-01")]
    va = df[(df.month >= pd.Timestamp("2024-01-01")) & (df.month < CUTOFF)]
    m3 = build(NUM)
    mae3, _, _, _ = score(m3, tr, va, NUM)
    print(f"\nextrapolate 1yr (train<2024, test 2024)  MAE S${mae3:,.0f}")
    log_row("2026-12-05", "linreg_log_year_2024holdout",
            "fit <2024, score 2024", "MAE_SGD", mae3,
            "one-year-ahead extrapolation of the year term")

    # ---- coefficients ----
    names = model.named_steps["pre"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["lr"].coef_, index=names).sort_values()
    print("\nmost negative:"); print(coefs.head(6).round(3))
    print("most positive:"); print(coefs.tail(6).round(3))


    print("as % effect:"); print((np.exp(coefs) - 1).round(3).tail(6))

    # ---- residuals ----
    resid = test["resale_price"] - pd.Series(pred, index=test.index)
    print("\nresidual by year:"); print(resid.groupby(test.month.dt.year).agg(["mean", "median", "count"]).round(0))
    print("MAE by year:", resid.abs().groupby(test.month.dt.year).mean().round(0))

    # ---- diagnostics (psm is DIAGNOSTIC ONLY — never a model feature) ----
    err = test.assign(pred=pred, err=resid)

    print("\nworst under-predictions:")
    print(err.nlargest(5, "err")[["town", "flat_type", "floor_area_sqm",
                                  "storey_range", "resale_price", "pred"]])
    print("\nworst over-predictions:")
    print(err.nsmallest(5, "err")[["town", "flat_type", "floor_area_sqm",
                                   "storey_range", "resale_price", "pred"]])
    print("\nmean error by flat type:")
    print(err.groupby("flat_type")["err"].mean().round(0).sort_values())

    df_sp = df.assign(psm=df.resale_price / df.floor_area_sqm)
    psm = df_sp.groupby(["town", "street_name"]).psm.median()
    t = psm.groupby(level=0).agg(["min", "max", "count"])
    t["ratio"] = (t["max"] / t["min"]).round(2)
    print("\nwithin-town street spread (price/sqm):")
    print(t[t["count"] >= 4].sort_values("ratio", ascending=False).head(10))
    
    print(coefs.filter(like="num__").round(3))
    print((np.exp(coefs.filter(like="num__")) - 1).round(3))



if __name__ == "__main__":
    main()