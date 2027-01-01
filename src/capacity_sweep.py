"""Phase 1 capacity sweep: num_leaves x min_child_samples on the frozen 4q tree.

Same folds and pipeline as cv_band_deterministic (index_4q loaded explicitly,
tree pinned). Only those two PARAMS keys move, and each setting is scored on
fold 2025 and fold 2026 separately. The controls to beat are fold 2025 = 28,739
and fold 2026 = 83,471.

Run from the repo root:  python src/capacity_sweep.py
"""
from types import SimpleNamespace

import numpy as np

import cv_band
import cv_band_deterministic

BASELINE = cv_band_deterministic.frozen_v8()
FOLDS = (2025, 2026)
CONTROL = (28_739, 83_471)

CAPACITY = [
    (63, 40), # the frozen params: the control run, must match both folds
    (31, 40),    # half the leaves, less capacity
    (127, 40),   # double the leaves, more capacity
    (63, 20),    # smaller leaves, finer splits
    (63, 80),    # larger leaves, coarser splits
]


def with_capacity(base, num_leaves, min_child_samples):
    params = {**base.PARAMS, "num_leaves": num_leaves,
              "min_child_samples": min_child_samples}
    return SimpleNamespace(**{**vars(base), "PARAMS": params})


def main():
    import lightgbm as lgb

    df = cv_band.load()
    df["log_area"] = np.log(df["floor_area_sqm"])

    print(f"{'leaves':>7}{'minchild':>10}{'fold':>6}{'MAE S$':>11}"
          f"{'bias S$':>11}{'iters':>8}  control")
    for nl, mcs in CAPACITY:
        frozen = with_capacity(BASELINE, nl, mcs)
        for i, year in enumerate(FOLDS):
            r = cv_band.one_fold(df, year, frozen, lgb)
            mark = "ok" if round(r["mae"]) == CONTROL[i] else "DIFF"
            print(f"{nl:>7}{mcs:>10}{year:>6}{r['mae']:>11,.0f}"
                  f"{r['bias']:>+11,.0f}{r['best_iter']:>8}  {mark}")


if __name__ == "__main__":
    main()
