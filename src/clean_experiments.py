from pathlib import Path

import pandas as pd
import csv

ROOT = Path(__file__).resolve().parents[1]

PHASE1_ROWS = [
    {"version": "B0", "models": ["b0_constant"], "change": "constant median", "decision": "baseline only; floor to beat"},
    {"version": "B1", "models": ["baseline_1_lookup"], "change": "town × flat_type lookup", "decision": "beats B0 by 18.4%, but 97% of error is stale-level bias"},
    {"version": "B1r", "models": ["baseline_1r_lookup_recent3"], "change": "recency lookup, best 3m window", "decision": "fair bar for linear; window was picked on test, validate before trusting"},
    {"version": "v1", "models": ["linreg_log_year"], "change": "log target + year term; 4 numeric + one-hot town, flat_type", "bias_2025": "+25,291", "bias_2026": "-10,118", "decision": "keep: first real model; year sets the level, report per-year"},
    {"version": "v2", "models": ["linreg_v2_features"], "change": "+ log_area, flat_model, lease_commence_date", "decision": "accept: +3.8% vs v1; next test street encoding"},
    {"version": "v3", "models": ["linreg_v3_street_te"], "change": "+ OOF smoothed street TE (k=15)", "decision": "keep for trees only: +2.6% vs v2 but 20.9% train-test gap; unusable in additive model"},
    {"version": "v4", "models": ["linreg_v4_street_dev"], "change": "street TE centred on town TE", "decision": "drop: algebraically null vs v3, the $2 difference is noise"},
    {"version": "v5a", "mae": "80,936", "change": "naive LGBM with year as feature", "decision": "rejected: trees cannot extrapolate (per-year MAE 78,967 in 2025, 82,983 in 2026), so linear must carry the time term"},
    {"version": "v5b", "models": ["lgbm_residual"], "change": "linear(year) + LGBM on residuals, street_te, lease_commence_date dropped; lease-drop linear only: 50,968", "bias_2026": "-37,477", "decision": "keep street_te; fix the time term next and re-measure 2026 first"},
    {"version": "v6", "mae": "39,151", "change": "carry-forward quarterly index, 3-quarter growth window", "bias_2025": "-23", "bias_2026": "-37,615", "decision": "treat 2026 bias as an information limit; report MAE by year, then accept it or use a published price index"},
    {"version": "v7", "models": ["holdout_index 4q"], "change": "index 4q on 2024 holdout (8q 44,956; 12q 45,597)", "basis": "2024 holdout", "decision": "single 2024 bias +836; keep 4q window, stop tuning the time term, report MAE by year"},
    {"version": "v8", "models": ["lgbm_index_4q"], "change": "growth window 4q instead of 3q", "bias_2025": "+2,497", "bias_2026": "-30,425", "decision": "promoted: production window, stop tuning the time term"},
    {"version": "v9", "models": ["composite_street_type_te"], "change": "street × flat_type composite TE (k=15, min 30), hierarchical fallback", "bias_2025": "+5,347", "bias_2026": "-25,752", "decision": "drop: 0.4% is inside noise; bias gain is re-levelling, not new information"},
    {"version": "v10", "models": ["exog_rpi_lag1"], "change": "published HDB RPI as time term, lag 1 quarter", "bias_2025": "-17,816", "bias_2026": "-20,968", "decision": "diagnostic only, not promoted: tighter but worse level; 2025 bought, 2026 paid for"},
    {"version": "v11", "models": ["cv_band_v8"], "change": "expanding CV band, frozen v8 config, folds 2023-26", "basis": "4-fold CV mean (2023-26)", "decision": "report a band, not a single number: mean 50,751 sd 26,924; v9/v10 differences are inside the spread"},
    {"version": "v12", "models": ["shift_4", "shift_2", "shift_1"], "change": "shift sweep on sealed test: shift 4 / 2 / 1", "decision": "not promoted: shift 4 reproduces v8; shift 2/1 worse (2026 bias -30,425 / -36,781 / -74,008); no fixed shift chosen"},
    {"version": "v13", "models": ["shift_cv_s4", "shift_cv_s1"], "change": "4-fold retrained shift sweep: shift 4 / shift 1", "basis": "4-fold CV mean (2023-26)", "decision": "shift 1 is the default when the index is rebuilt yearly (level win, not spread); shift 4 stays as fallback; report both[^v13]"},
]

PHASE1_NOTES = [
    "[^v13]: v13b added no new MAE; per-fold bias (shift 4 / shift 1): 2023 -51,648 / -8,087; 2024 -17,580 / +13,239; 2025 -23 / -24,028; 2026 -84,872 / -22,715.",
]


def write_phase1_table(cleaned_df: pd.DataFrame, path: Path) -> None:
    mae_by_model = (
        cleaned_df[cleaned_df["metric_name"] == "MAE_SGD"]
        .set_index("model")["metric_value"]
        .to_dict()
    )
    lines = [
        "# Phase 1 table",
        "",
        "| version | change | MAE S$ | basis | 2025 bias | 2026 bias | decision |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for row in PHASE1_ROWS:
        if "mae" in row:
            mae = row["mae"]
        else:
            mae = " / ".join(f"{mae_by_model[m]:,.0f}" for m in row["models"])
        lines.append(
            f"| {row['version']} | {row['change']} | {mae} | {row.get('basis', 'sealed test 2025-26')} "
            f"| {row.get('bias_2025', '')} | {row.get('bias_2026', '')} | {row['decision']} |"
        )
    lines += ["", *PHASE1_NOTES]
    Path(path).write_text("\n".join(lines) + "\n")

def clean_experiments(experiments_df: pd.DataFrame) -> pd.DataFrame:
    """
        The function should take a dataframe which contains a CSV and clean up values in the dataframe. The conditions that should be applied are

        1. Remove rows that does not have 6 fields filled in the dataframe cannot be more or less
        2. its metric_value  is not a number
        3. an earlier row has the same model, metric_name and metric_value as the current row (mostly to remove any duplicates)
        4. filter out 2026-12-16 specifically shift_4, shift_2 or shift_1 models with 39151, 40939, 64772
    """
    
    cleaned_df = experiments_df.dropna(how='any', subset=['date', 'model', 'params', 'metric_name', 'metric_value', 'notes']).copy()

    cleaned_df['metric_value'] = pd.to_numeric(cleaned_df['metric_value'], errors='coerce')
    cleaned_df = cleaned_df.dropna(subset=['metric_value'])

    cleaned_df = cleaned_df.drop_duplicates(subset=['model', 'metric_name', 'metric_value'], keep='first')

    dates = pd.to_datetime(cleaned_df['date'], errors='coerce')
    excluded = (
        (dates == pd.Timestamp('2026-12-16'))
        & (
            ((cleaned_df['model'] == 'shift_4') & (cleaned_df['metric_value'] == 39151))
            | ((cleaned_df['model'] == 'shift_2') & (cleaned_df['metric_value'] == 40939))
            | ((cleaned_df['model'] == 'shift_1') & (cleaned_df['metric_value'] == 64772))
        )
    )
    cleaned_df = cleaned_df[~excluded].reset_index(drop=True)

    return cleaned_df



if __name__ == "__main__":
    with open(ROOT / "experiments.csv", newline="") as f:
        rows = list(csv.reader(f))
    header, data = rows[0], [row for row in rows[1:] if len(row) == 6]
    experiments_df = pd.DataFrame(data, columns=header)
    cleaned_df = clean_experiments(experiments_df)
    print("Cleaned DataFrame:")
    print(cleaned_df)
    write_phase1_table(cleaned_df, ROOT / "notes" / "phase1-table.md")