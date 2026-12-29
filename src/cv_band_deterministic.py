"""v14 — the CV band on the config it was always meant to be, with LightGBM pinned.

cv_band.py finds its frozen config by scanning src/ for the first module that
exposes build_index / attach_index / design / PARAMS / LIN / CAT / GBM_NUM.
index_4q exposes only build_index at module level, so the scan skips it and
loads time_index.py instead: the 3-quarter growth window of v6, not the 4-quarter
window of v8. That is why cv_band's fold 3 is 28,821 / -23, which is v6's 2025
row, while v8's 2025 is 28,739 / +2,497.

This script loads index_4q explicitly, pins the tree for determinism
(deterministic=True and force_col_wise=True on top of the frozen params, per the
LightGBM docs), and runs the same four folds.

Prediction recorded before the run: fold 3 lands on v8's 2025 row (28,739 and
+2,497), and the fold 4 iteration count is the same on two consecutive runs.

Run from the repo root:  python src/cv_band_deterministic.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import cv_band
import index_4q

PINNED = {"deterministic": True, "force_col_wise": True}


def frozen_v8():
    """index_4q's build_index (window 4) plus the v6 names it reads its config from."""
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


def main():
    import lightgbm as lgb

    frozen = frozen_v8()
    print(f"config: index_4q, window {index_4q.WINDOW}q, PARAMS + {PINNED}")
    df = cv_band.load()
    df["log_area"] = np.log(df["floor_area_sqm"])

    rows = [cv_band.one_fold(df, year, frozen, lgb) for year in cv_band.FOLD_YEARS]

    print(f"\n{'fold':<6}{'year':<7}{'n':>8}{'MAE S$':>11}{'bias S$':>11}{'iters':>8}{'growth':>9}")
    for i, r in enumerate(rows, 1):
        print(f"{i:<6}{r['year']:<7}{r['n']:>8,}{r['mae']:>11,.0f}"
              f"{r['bias']:>+11,.0f}{r['best_iter']:>8}"
              f"{100 * (np.exp(4 * r['growth']) - 1):>7.1f}%")

    maes = np.array([r["mae"] for r in rows])
    print(f"\nmean {maes.mean():,.0f}   sd {maes.std(ddof=1):,.0f}   "
          f"min {maes.min():,.0f}   max {maes.max():,.0f}")

    f3 = rows[2]
    print(f"control, fold 3 against v8 production 2025: "
          f"MAE {f3['mae']:,.0f} vs 28,739   bias {f3['bias']:+,.0f} vs +2,497")


if __name__ == "__main__":
    main()
