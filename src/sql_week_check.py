import duckdb
import pandas as pd

HDB = "notebooks/data/processed/hdb_clean.parquet"
LOOKUP = "data/town_region.csv"


def report(name, got, exp, key):
    """Compare two frames on one key column; print OK or the first mismatch."""
    g = got.sort_values(key).reset_index(drop=True)
    e = exp.sort_values(key).reset_index(drop=True)
    if g[key].tolist() != e[key].tolist():
        print(name, "MISMATCH keys; sql only:", set(g[key]) - set(e[key]),
              "pandas only:", set(e[key]) - set(g[key]))
        return
    for col in e.columns:
        if col == key:
            continue
        d = (g[col] - e[col]).abs()
        if d.max() > 0.01:
            i = d.idxmax()
            print(name, "MISMATCH", col, "at", g.loc[i, key],
                  "sql", g.loc[i, col], "pandas", e.loc[i, col])
            return
    print(name, "OK", len(g), "rows")


def q1():
    con = duckdb.connect()
    # one row per region: region, n, mean_price duckdb 
    sql = con.sql("""
        SELECT lookup.region,
               COUNT(*) AS n,
               ROUND(AVG(sales.resale_price), 2) AS mean_price
        FROM 'notebooks/data/processed/hdb_clean.parquet' sales
        JOIN 'data/town_region.csv' lookup ON sales.town = lookup.town
        GROUP BY lookup.region
        ORDER BY lookup.region
    """).df()

    df = pd.read_parquet(HDB)
    lookup = pd.read_csv(LOOKUP)
    m = df.merge(lookup, on="town", how="left")
    assert m["region"].notna().all(), "a town fell out of the lookup"
    exp = (
        m.groupby("region")
        .agg(n=("resale_price", "size"), mean_price=("resale_price", "mean"))
        .reset_index()
    )
    exp["mean_price"] = exp["mean_price"].round(2)

    report("q1 join", sql, exp, "region")


if __name__ == "__main__":
    q1()
