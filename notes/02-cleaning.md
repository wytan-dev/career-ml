# Cleaning data

---

Today's progress is small, but I have cleaned the data through winsorization and removing duplicates whilst also adding new features such as flat age and storey mid. 

The winsorization was done on the resale price and floor area sqm columns. The resale price column was winsorized at the 0.1% and 99.9% percentiles, while the floor area sqm column was winsorized at the 1% and 99% percentiles.

What is winsorization? Winsorization is a statistical technique that involves replacing extreme values in a dataset with less extreme values to reduce the impact of outliers. In this case, the extreme values in the resale price and floor area sqm columns were replaced with the values at the specified percentiles, effectively capping the data and reducing the influence of outliers on subsequent analyses.

This is important because outliers can skew the results of statistical analyses and machine learning models, leading to inaccurate predictions and insights. By winsorizing the data, we can ensure that our analyses are more robust and reliable.
