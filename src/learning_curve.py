"""v15 - the learning curve on the pinned 4q config.

notes/13 Decision 2, written down on 2026-12-14 and run today. The axes are
training rows on x and error on y, never price against time.

Prediction on record: fold 4 (2026) converges at a high error rather than
closing a gap, because the 2026 regime is not in the training rows at any
size. Fold 3 (2025) is the control and should converge at a low one.

Same config as cv_band_deterministic.py: index_4q loaded explicitly, the tree
pinned with deterministic=True and force_col_wise=True.

Run from the repo root:  python src/learning_curve.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import cv_band
import index_4q
from common import build, target_encode_oof

PINNED = {"deterministic": True, "force_col_wise": True}
FRACTIONS = [0.25, 0.5, 0.75, 1.0]      # 1.0 first: the control must reproduce the band
YEARS = [2025, 2026]         # then 2025 and 2026 across 0.25, 0.5, 0.75, 1.0
SEED = 0


def frozen_v8():
    v6 = index_4q.v6
    return SimpleNamespace(
        build_index=index_4q.build_index,
        attach_index=v6.attach_index,
        design=v6.design,
        PARAMS={**v6.PARAMS, **PINNED},
        LIN=v6.LIN,
        CAT=v6.CAT,
        GBM_NUM=v6.GBM_NUM,
    )


def fold_at(df, year, frac, frozen, lgb):
    """cv_band.one_fold, with the training rows cut to a random `frac` of the fold."""
    train = df[df["month"] < f"{year}-01-01"].copy()
    valid = df[df["month"].dt.year == year].copy()
    if frac < 1.0:
        train = train.sample(frac=frac, random_state=SEED)

    y = np.log1p(train["resale_price"])
    tr_te, va_te, _, _ = target_encode_oof(train, valid, "street_name", y, k=15)
    train["street_te"] = tr_te
    valid["street_te"] = va_te

    lagged, growth = frozen.build_index(train)
    train["idx"] = frozen.attach_index(train, lagged, growth)
    valid["idx"] = frozen.attach_index(valid, lagged, growth)

    lin = build(frozen.LIN, frozen.CAT)
    lin.fit(train[frozen.LIN + frozen.CAT], y)
    resid = y - lin.predict(train[frozen.LIN + frozen.CAT])

    Xtr = frozen.design(train, frozen.GBM_NUM, frozen.CAT)
    Xva = frozen.design(valid, frozen.GBM_NUM, frozen.CAT).reindex(
        columns=Xtr.columns, fill_value=0.0)

    probe_mask = (train["month"] >= f"{year - 1}-01-01").values
    probe = lgb.LGBMRegressor(**frozen.PARAMS)
    probe.fit(Xtr[~probe_mask], resid[~probe_mask],
              eval_set=[(Xtr[probe_mask], resid[probe_mask])], eval_metric="l1",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best = probe.best_iteration_ or frozen.PARAMS["n_estimators"]

    gbm = lgb.LGBMRegressor(**{**frozen.PARAMS, "n_estimators": best})
    gbm.fit(Xtr, resid)

    train_pred = np.expm1(lin.predict(train[frozen.LIN + frozen.CAT]) + gbm.predict(Xtr))
    pred = np.expm1(lin.predict(valid[frozen.LIN + frozen.CAT]) + gbm.predict(Xva))
    train_price = train["resale_price"].to_numpy()
    price = valid["resale_price"].to_numpy()

    train_mae = float(np.mean(np.abs(train_price - train_pred)))
    abs_err = np.abs(price - pred)
    k = max(1, int(round(0.10 * len(abs_err))))
    return {
        "year": year, "frac": frac, "n_train": len(train), "n_valid": len(valid),
        "iters": best, "train_mae": train_mae, "mae": float(abs_err.mean()),
        "p90": float(np.percentile(abs_err, 90)),
        "worst10": float(np.sort(abs_err)[-k:].mean()),
    }


def main():
    import lightgbm as lgb
    frozen = frozen_v8()
    print(f"config: index_4q, window {index_4q.WINDOW}q, PARAMS + {PINNED}, seed {SEED}")
    df = cv_band.load()
    df["log_area"] = np.log(df["floor_area_sqm"])

    print(f"\n{'year':<6}{'frac':>6}{'n_train':>9}{'iters':>7}"
          f"{'train MAE':>11}{'val MAE':>10}{'p90':>9}{'worst10':>10}")
    for year in YEARS:
        for frac in FRACTIONS:
            r = fold_at(df, year, frac, frozen, lgb)
            print(f"{r['year']:<6}{r['frac']:>6.2f}{r['n_train']:>9,}{r['iters']:>7}"
                  f"{r['train_mae']:>11,.0f}{r['mae']:>10,.0f}"
                  f"{r['p90']:>9,.0f}{r['worst10']:>10,.0f}")


if __name__ == "__main__":
    main()
