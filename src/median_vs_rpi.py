import numpy as np
import pandas as pd

df = pd.read_parquet("notebooks/data/processed/hdb_clean.parquet")
df["quarter"] = pd.to_datetime(df["month"]).dt.to_period("Q").astype(str)
med = df.groupby("quarter")["resale_price"].median().rename("median_price")
med = np.log1p(med)

rpi = pd.read_csv("data/rpi_quarterly.csv")
rpi["quarter"] = rpi["quarter"].str.replace("-", "", regex=False)
rpi["log_rpi"] = np.log(rpi["index"])
log_rpi = rpi.set_index("quarter")["log_rpi"]

out = pd.DataFrame({"log_med": med, "log_rpi": log_rpi}).loc["2019Q1":"2026Q3"]
out = out - out.loc["2019Q1"]          # both set to 0 at 2019Q1
out["gap"] = out["log_med"] - out["log_rpi"]
print(out.round(3).to_string())
print("rows:", len(out), "max abs gap:", round(out["gap"].abs().max(), 4))

out["med_yoy"] = out["log_med"].diff(4)
out["rpi_yoy"] = out["log_rpi"].diff(4)
print(out[["med_yoy", "rpi_yoy"]].dropna().round(3).to_string())

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 4))
x = list(range(len(out)))
ax.plot(x, out["log_med"], marker="o", ms=3, label="sample quarterly median, log")
ax.plot(x, out["log_rpi"], marker="o", ms=3, label="log RPI")
ax.set_xticks(x)
ax.set_xticklabels(out.index, rotation=90, fontsize=7)
ax.set_ylabel("log change since 2019Q1")
ax.legend()
fig.tight_layout()
fig.savefig("notebooks/fig_median_vs_rpi.png", dpi=150)
print("saved notebooks/fig_median_vs_rpi.png")
