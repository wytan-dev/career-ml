"""v15 — four-fold shift sweep on the explicit 4q config, with LightGBM pinned.

shift_cv.py used the same config scan as cv_band.py, so it picked time_index.py
(v6, tail(3)) and ran without determinism flags. This script uses the same explicit
index_4q config and pinned parameters as cv_band_deterministic.py, with the
4-quarter growth window for both shifts.

Control: shift 4 must reproduce cv_band_deterministic's four fold MAEs
(53,102 / 30,104 / 28,739 / 83,471) to the dollar.

Run from the repo root:  python src/shift_cv_deterministic.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import cv_band
import cv_band_deterministic
import index_4q
from common import build, load, log_row, target_encode_oof

FOLD_YEARS = [2023, 2024, 2025, 2026]
SHIFTS = (4, 1)
BAND = {2023: 53_102, 2024: 30_104, 2025: 28_739, 2026: 83_471}
PREDICTED_WINNER = {2024: 1, 2025: 4, 2026: 1}


def build_index(train, shift, frozen):
    """Quarterly median log price, shifted back so no row sees its own quarter."""
    if shift == 4:
        return frozen.build_index(train)
    tmp = pd.DataFrame({"q": train["month"].dt.to_period("Q"),
                        "y": np.log1p(train["resale_price"])})
    med = tmp.groupby("q")["y"].median()
    lagged = med.shift(shift).bfill()
    growth = lagged.diff().dropna().tail(index_4q.WINDOW).mean()
    return lagged, growth


def one_fold(df, year, frozen, lgb):
    """One fold: train < year, score that year. Both shifts on the same rows."""
    train = df[df["month"] < f"{year}-01-01"].copy()
    valid = df[df["month"].dt.year == year].copy()
    assert len(valid) > 0, f"no rows in {year}"

    y = np.log1p(train["resale_price"])
    tr_te, va_te, _, _ = target_encode_oof(train, valid, "street_name", y, k=15)
    train["street_te"] = tr_te
    valid["street_te"] = va_te

    out = []
    for shift in SHIFTS:
        lagged, growth = build_index(train, shift, frozen)
        tr = train.assign(idx=frozen.attach_index(train, lagged, growth))
        va = valid.assign(idx=frozen.attach_index(valid, lagged, growth))

        lin = build(frozen.LIN, frozen.CAT)
        lin.fit(tr[frozen.LIN + frozen.CAT], y)
        resid = y - lin.predict(tr[frozen.LIN + frozen.CAT])

        Xtr = frozen.design(tr, frozen.GBM_NUM, frozen.CAT)
        Xva = frozen.design(va, frozen.GBM_NUM, frozen.CAT).reindex(
            columns=Xtr.columns, fill_value=0.0)

        probe_mask = (tr["month"] >= f"{year - 1}-01-01").values
        probe = lgb.LGBMRegressor(**frozen.PARAMS)
        probe.fit(Xtr[~probe_mask], resid[~probe_mask],
                  eval_set=[(Xtr[probe_mask], resid[probe_mask])], eval_metric="l1",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        best = probe.best_iteration_ or frozen.PARAMS["n_estimators"]

        gbm = lgb.LGBMRegressor(**{**frozen.PARAMS, "n_estimators": best})
        gbm.fit(Xtr, resid)

        pred = np.expm1(lin.predict(va[frozen.LIN + frozen.CAT]) + gbm.predict(Xva))
        price = va["resale_price"].to_numpy()
        out.append({"shift": shift, "mae": float(np.mean(np.abs(price - pred))),
                    "bias": float(np.mean(price - pred)), "best_iter": best,
                    "growth": float(growth), "n": len(va)})
    return {"year": year, "n": len(valid), "by_shift": {o["shift"]: o for o in out}}


def main():
    import lightgbm as lgb

    frozen = cv_band_deterministic.frozen_v8()
    print(f"config: index_4q, window {index_4q.WINDOW}q, "
          f"PARAMS + {cv_band_deterministic.PINNED}")
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])

    rows = [one_fold(df, year, frozen, lgb) for year in FOLD_YEARS]

    print(f"\n{'fold':<6}{'year':<6}{'n':>7}  | {'shift 4':<42} | {'shift 1':<33} | winner")
    print(f"{'':21}| {'MAE S$':>12}  {'bias S$':>10}  {'growth':>7}  {'iters':>6} | "
          f"{'MAE S$':>12}  {'bias S$':>10}  {'growth':>7} |")
    for i, r in enumerate(rows, 1):
        a, b = r["by_shift"][4], r["by_shift"][1]
        win = 4 if a["mae"] < b["mae"] else 1
        print(f"{i:<6}{r['year']:<6}{r['n']:>7,}  | "
              f"{a['mae']:>12,.0f}  {a['bias']:>+10,.0f}  {100*(np.exp(4*a['growth'])-1):>6.1f}%  {a['best_iter']:>6} | "
              f"{b['mae']:>12,.0f}  {b['bias']:>+10,.0f}  {100*(np.exp(4*b['growth'])-1):>6.1f}% | {win}")

    print("\ncontrol, shift 4 vs cv_band_deterministic:")
    diffs = []
    for r in rows:
        got = r["by_shift"][4]["mae"]
        want = BAND[r["year"]]
        diffs.append(abs(got - want))
        print(f"  {r['year']}  {got:>10,.0f}  expected {want:>10,.0f}  diff {got - want:+,.0f}")
    assert all(d < 0.5 for d in diffs), "shift 4 diverged from the new band"
    print("  PASS")

    for shift in SHIFTS:
        maes = np.array([r["by_shift"][shift]["mae"] for r in rows])
        print(f"\nshift {shift}: mean {maes.mean():,.0f}   sd {maes.std(ddof=1):,.0f}   "
              f"per fold {[round(m) for m in maes]}")

    print("\nprediction scorecard (folds 2024-2026):")
    hits = 0
    for r in rows:
        if r["year"] not in PREDICTED_WINNER:
            continue
        a, b = r["by_shift"][4], r["by_shift"][1]
        win = 4 if a["mae"] < b["mae"] else 1
        ok = win == PREDICTED_WINNER[r["year"]]
        hits += ok
        print(f"  fold {r['year']}: predicted shift {PREDICTED_WINNER[r['year']]}, "
              f"got shift {win}  {'ok' if ok else 'MISS'}")
    print(f"  {hits}/3 held")

    for shift in SHIFTS:
        maes = np.array([r["by_shift"][shift]["mae"] for r in rows])
        log_row(pd.Timestamp.now().date().isoformat(), f"shift_cv_det_s{shift}",
                f"explicit index_4q (4q window), deterministic=True, force_col_wise=True, shift {shift}",
                "MAE_SGD", float(maes.mean()),
                f"mean {maes.mean():,.0f} sd {maes.std(ddof=1):,.0f}; "
                f"per fold {[round(m) for m in maes]}")


if __name__ == "__main__":
    main()
