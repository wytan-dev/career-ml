"""v13 — does the shift sweep behave the same way inside the folds?

v11 ran the frozen v8 config across four expanding folds (2023-2026). v12 swept the
index shift on the 2025-26 test split and found shift 4 -> 36,972, shift 2 -> 38,455,
shift 1 -> 55,008, with the growth read moving 4.7 -> 5.5 -> 8.1%/yr. This puts the
sweep inside the four folds: shift 4 and shift 1, same folds, same features, only
the shift changes.

Prediction recorded before the run (official RPI growth: 2021 +12.7%, 2022 +10.4%,
2023 +4.9%, 2024 +9.7%, 2025 +2.9%; shift 4 reads Y-2, shift 1 reads Y-1):
  fold 2024 -> shift 1 wins  (reads 2023 +4.9% vs 2022 +10.4%)
  fold 2025 -> shift 4 wins  (reads 2023 +4.9% vs 2024 +9.7%)
  fold 2026 -> shift 1 wins  (reads 2025 +2.9% vs 2024 +9.7%)
If that ordering holds, no fixed shift is right: the score is set by which year the
growth window happens to land on.

Control: shift 4 must reproduce cv_band's four fold MAEs (55,648 / 31,657 / 28,821 /
86,879, mean 50,751) to the dollar, or the reimplementation has diverged.

Run from the repo root:  python src/shift_cv.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import build, load, log_row, target_encode_oof

SRC = Path(__file__).resolve().parent
FOLD_YEARS = [2023, 2024, 2025, 2026]
SHIFTS = (4, 1)
CV_BAND = {2023: 55_648, 2024: 31_657, 2025: 28_821, 2026: 86_879}
PREDICTED_WINNER = {2024: 1, 2025: 4, 2026: 1}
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


def build_index(train, shift):
    """Quarterly median log price, shifted back so no row sees its own quarter."""
    tmp = pd.DataFrame({"q": train["month"].dt.to_period("Q"),
                        "y": np.log1p(train["resale_price"])})
    med = tmp.groupby("q")["y"].median()
    lagged = med.shift(shift).bfill()
    growth = lagged.diff().dropna().tail(3).mean()
    return lagged, growth


def attach_index(df, lagged, growth, frozen):
    return frozen.attach_index(df, lagged, growth)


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
        lagged, growth = build_index(train, shift)
        tr = train.assign(idx=attach_index(train, lagged, growth, frozen))
        va = valid.assign(idx=attach_index(valid, lagged, growth, frozen))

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

    frozen = load_frozen()
    df = load()
    df["log_area"] = np.log(df["floor_area_sqm"])

    rows = [one_fold(df, year, frozen, lgb) for year in FOLD_YEARS]

    print(f"\n{'fold':<6}{'year':<6}{'n':>7}  | {'shift 4':<33} | {'shift 1':<33} | winner")
    print(f"{'':21}| {'MAE S$':>12}  {'bias S$':>10}  {'growth':>7} | {'MAE S$':>12}  {'bias S$':>10}  {'growth':>7} |")
    for i, r in enumerate(rows, 1):
        a, b = r["by_shift"][4], r["by_shift"][1]
        win = 4 if a["mae"] < b["mae"] else 1
        print(f"{i:<6}{r['year']:<6}{r['n']:>7,}  | "
              f"{a['mae']:>12,.0f}  {a['bias']:>+10,.0f}  {100*(np.exp(4*a['growth'])-1):>6.1f}%  | "
              f"{b['mae']:>12,.0f}  {b['bias']:>+10,.0f}  {100*(np.exp(4*b['growth'])-1):>6.1f}%  | {win}")


    # wiring control: shift 4 must land on cv_band's numbers to the dollar
    print("\ncontrol, shift 4 vs cv_band:")
    for r in rows:
        got, want = r["by_shift"][4]["mae"], CV_BAND[r["year"]]
        print(f"  {r['year']}  {got:>10,.0f}  expected {want:>10,.0f}  diff {got - want:+,.0f}")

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
        log_row(pd.Timestamp.now().date().isoformat(), f"shift_cv_s{shift}",
                f"folds {FOLD_YEARS}, frozen v8 config, index shift {shift}",
                "MAE_SGD", float(maes.mean()),
                f"mean {maes.mean():,.0f} sd {maes.std(ddof=1):,.0f}; "
                f"per fold {[round(m) for m in maes]}")


if __name__ == "__main__":
    main()
