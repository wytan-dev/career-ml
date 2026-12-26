# Cleaning data

---

Today's progress is small, but I have cleaned the data through winsorization and removing duplicates whilst also adding new features such as flat age and storey mid. 

The winsorization was done on the resale price column only: a copy, `resale_price_w`, caps the price at the 1st and 99th percentiles (S$235,000 to S$1,120,000). The raw `resale_price` column is kept beside it, and the models train on the raw column. Floor area is not winsorized.

What is winsorization? Winsorization is a statistical technique that involves replacing extreme values in a dataset with less extreme values to reduce the impact of outliers. In this case, the extreme resale prices in the copy are replaced with the values at the specified percentiles, effectively capping the column and reducing the influence of outliers on charts and analyses.

This is important because outliers can skew the results of statistical analyses and machine learning models, leading to inaccurate predictions and insights. By winsorizing the data, we can ensure that our analyses are more robust and reliable.
