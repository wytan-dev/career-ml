# SQL week (issue #2) — three queries on hdb_clean

Data: notebooks/data/processed/hdb_clean.parquet, 246,202 rows. Engine: DuckDB, run from the repo root. Every SQL answer is checked against pandas; same rows, same keys, numbers within S$0.01.

## 1. Join — town lookup [write data/town_region.csv: town,region for every town in the data; join on town; returns region, n, mean resale_price to the cent; check: pandas left-merge, assert no null region, groupby region size/mean; break: delete one town, check must fail]

What it must do: write `data/town_region.csv` with header `town,region`, one row for every town that appears in the data. The query joins the sales to that lookup on `town` and returns one row per region: region name, number of sales, mean resale price to the cent.

How pandas decides: left-merge the lookup onto the data, assert there is no null region, then group by region for size and mean. Same regions, same counts, mean within S$0.01.

Deliberate break: delete one town from the csv; the assert must go red.

## 2. Grouped aggregation — town x flat_type medians [returns town, flat_type, n, med; one row per pair, sorted by town then flat_type; check: pandas groupby size+median, sort both sides, compare keys then n then med; break: swap median() for avg(), keys and n still match but med must differ]

What it must do: return `town`, `flat_type`, `n` and `med`, one row per town x flat_type pair, ordered by town then flat_type. `med` is the median resale price; `n` is how many sales the median rests on.

How pandas decides: group by town and flat_type for size and median; sort both sides by the same two columns; compare the keys first, then n exactly, then med to the cent.

Deliberate break: replace `median()` with `avg()` in the SQL; the keys and n still match, so the check has to catch it on med alone.

## 3. Window function — 4-quarter rolling median by town [step 1: one median per town per quarter, label from month as 2024Q1; step 2: median over the current quarter plus the 3 before it in the same town, first 3 rows of each town still numeric; check: sort by town then quarter, rolling(4, min_periods=1).median() per town; break: drop min_periods=1, first 3 rows must differ]

What it must do: first get one median per town per quarter (quarter label built from `month`, like 2024Q1). Then add to every town-quarter row the median of that quarter and the three before it in the same town. The first three quarters of each town must still carry a number, not a blank.

How pandas decides: group by town and quarter for the medians, sort by town then quarter, then `rolling(4, min_periods=1).median()` within each town. Compare q_med and roll4 to the cent.

Deliberate break: drop `min_periods=1`; the first three rows of each town must disagree.

## How I'll check

A script, `notebooks/sql_week_check.py` (or a notebook cell), runs the three SQL queries and compares each with the pandas check above. It prints OK per query, or the first mismatching key.

---

Reading notes from 2026-12-21, for reference when writing the SQL:
- GROUP BY collapses many rows into one per group; a window function (`func(...) OVER (...)`) computes across a group but keeps every row.
- `PARTITION BY town` = the slices (same idea as GROUP BY, no collapse). `ORDER BY quarter` = order inside a slice, so "previous row" means something. `ROWS BETWEEN 3 PRECEDING AND CURRENT ROW` = the frame (this row plus the three before it).
- WHERE runs before window functions, so a window result cannot be filtered in the same query; wrap in a subquery and filter outside.
- Ties in ranking: RANK() gives 1,1,3; DENSE_RANK() gives 1,1,2; ROW_NUMBER() gives 1,2,3 (pandas: method="min", "dense", "first").
- pandas rolling(4) returns NaN until it has 4 rows; SQL's frame returns the median of however many rows exist. Use min_periods=1 to match.
