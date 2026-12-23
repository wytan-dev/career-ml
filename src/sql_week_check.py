import duckdb
import pandas as pd

HDB = "notebooks/data/processed/hdb_clean.parquet"
LOOKUP = "data/town_region.csv"


def report(name, got, exp, key):
    """Compare two frames on one (or more) key columns; print OK or first mismatch."""
    keys = [key] if isinstance(key, str) else list(key)
    g = got.sort_values(keys).reset_index(drop=True)
    e = exp.sort_values(keys).reset_index(drop=True)
    gk = list(map(tuple, g[keys].to_numpy()))
    ek = list(map(tuple, e[keys].to_numpy()))
    if gk != ek:
        print(name, "MISMATCH keys; sql only:", set(gk) - set(ek),
              "pandas only:", set(ek) - set(gk))
        return
    for col in e.columns:
        if col in keys:
            continue
        d = (g[col].astype(float) - e[col].astype(float)).abs()
        if d.max() > 0.01:
            i = d.idxmax()
            print(name, "MISMATCH", col, "at", tuple(g.loc[i, keys]),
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
    
    
    
def q2():
    con = duckdb.connect()
    sql = con.sql("""
        SELECT town,
               flat_type,
               COUNT(*) AS n,
               MEDIAN(resale_price) AS med
        FROM 'notebooks/data/processed/hdb_clean.parquet'
        GROUP BY town, flat_type
        ORDER BY town, flat_type
    """).df()

    df = pd.read_parquet(HDB)
    exp = (
        df.groupby(["town", "flat_type"], dropna=False)
        .agg(n=("resale_price", "size"), med=("resale_price", "median"))
        .reset_index()
    )
    report("q2 group", sql, exp, ["town", "flat_type"])



if __name__ == "__main__":
    q1()
    q2()
