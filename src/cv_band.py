"""v11 — is 36,972 one lucky split?

Expanding-window check on the frozen v8 config. Four folds, one per year:
fold year Y trains on everything before 1 Jan Y and scores only year Y.
Nothing is re-tuned; the folds change and nothing else.

Folds 3 and 4 (2025, 2026) are the two halves of the number we report, so the
spread across all four says whether 36,972 is typical or a lucky draw.

Run from the repo root:  python src/cv_band.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from common import build, load, log_row, target_encode_oof

SRC = Path(__file__).resolve().parent
FOLD_YEARS = [2023, 2024, 2025, 2026]
REQUIRED = ("build_index", "attach_index", "design", "PARAMS", "LIN", "CAT", "GBM_NUM")


def load_frozen():
    """Find the frozen 4q index script by what it exposes, not by its filename."""
    for path in sorted(SRC.glob("*.py")):
        if path.name in ("common.py", Path(__file__).name):
            continue
        text = path.read_text(errors="ignore")
        if "def build_index" not in text or "def attach_index" not in text:
            continue        # skip the import entirely: side effects, and it is a guess
        try:
            spec = importlib.util.spec_from_file_location(f"frozen_{path.stem}", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
        except Exception:
            continue
        if all(hasattr(mod, name) for name in REQUIRED):
            print(f"frozen config loaded from {path.name}")
            return mod
    raise SystemExit("No module in src/ exposes " + ", ".join(REQUIRED))


def one_fold(df, year, frozen, lgb):
    train = df[df["month"] < f"{year}-01-01"].copy()
    valid = df[df["month"].dt.year == year].copy()
    assert len(valid) > 0, f"no rows in {year}"

    y = np.log1p(train["resale_price"])
    tr_te, va_te, _, _ = target_encode_oof(train, valid, "street_name", y, k=15)
    train["street_te"] = tr_te
    valid["street_te"] = va_te

    # the index is rebuilt inside every fold, from that fold's training rows only
    lagged, growth = frozen.build_index(train)
    train["idx"] = frozen.attach_index(train, lagged, growth)
    valid["idx"] = frozen.attach_index(valid, lagged, growth)

    lin = build(frozen.LIN, frozen.CAT)
    lin.fit(train[frozen.LIN + frozen.CAT], y)
    resid = y - lin.predict(train[frozen.LIN + frozen.CAT])

    Xtr = frozen.design(train, frozen.GBM_NUM, frozen.CAT)
    Xva = frozen.design(valid, frozen.GBM_NUM, frozen.CAT).reindex(
        columns=Xtr.columns, fill_value=0.0)

    # early stopping on the last 12 months of this fold's training window
    probe_mask = (train["month"] >= f"{year - 1}-01-01").values
    probe = lgb.LGBMRegressor(**frozen.PARAMS)
    probe.fit(Xtr[~probe_mask], resid[~probe_mask],
              eval_set=[(Xtr[probe_mask], resid[probe_mask])], eval_metric="l1",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best = probe.best_iteration_ or frozen.PARAMS["n_estimators"]

    gbm = lgb.LGBMRegressor(**{**frozen.PARAMS, "n_estimators": best})
    gbm.fit(Xtr, resid)

    pred = np.expm1(lin.predict(valid[frozen.LIN + frozen.CAT]) + gbm.predict(Xva))
    price = valid["resale_price"].to_numpy()
    return {
        "year": year, "n": len(valid), "best_iter": best,
        "mae": float(np.mean(np.abs(price - pred))),
        "bias": float(np.mean(price - pred)),
        "growth": float(growth), "pred": pred, "price": price,
    }


def main():
    import lightgbm as lgb

    frozen = load_frozen()
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])

    rows = [one_fold(df, year, frozen, lgb) for year in FOLD_YEARS]

    print(f"\n{'fold':<6}{'year':<7}{'n':>8}{'MAE S$':>11}{'bias S$':>11}{'iters':>8}{'growth':>9}")
    for i, r in enumerate(rows, 1):
        print(f"{i:<6}{r['year']:<7}{r['n']:>8,}{r['mae']:>11,.0f}"
              f"{r['bias']:>+11,.0f}{r['best_iter']:>8}{100*(np.exp(4*r['growth'])-1):>8.1f}%")

    maes = np.array([r["mae"] for r in rows])
    print(f"\nmean {maes.mean():,.0f}   sd {maes.std(ddof=1):,.0f}   "
          f"min {maes.min():,.0f}   max {maes.max():,.0f}   "
          f"spread {maes.max() - maes.min():,.0f}")

    test_rows = [r for r in rows if r["year"] in (2025, 2026)]
    if test_rows:
        pooled_pred = np.concatenate([r["pred"] for r in test_rows])
        pooled_price = np.concatenate([r["price"] for r in test_rows])
        pooled = float(np.mean(np.abs(pooled_price - pooled_pred)))
        print(f"2025+2026 pooled MAE {pooled:,.0f}   vs production v8 36,972   "
              f"({100*(pooled - 36_972)/36_972:+.1f}%)")
        print(f"the two halves: {test_rows[0]['mae']:,.0f} and {test_rows[1]['mae']:,.0f}")

    log_row(pd.Timestamp.now().date().isoformat(), "cv_band_v8",
            f"expanding folds {FOLD_YEARS}, frozen v8 config, no re-tuning",
            "MAE_SGD", float(maes.mean()),
            f"mean {maes.mean():,.0f} sd {maes.std(ddof=1):,.0f} across folds; "
            f"per-fold {[round(m) for m in maes]}")


if __name__ == "__main__":
    main()
