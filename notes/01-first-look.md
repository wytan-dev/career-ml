# First Looks
---

Here are some of the first observations tha I have made for the data set that is currently being looked at. I will be adding more observations as I go along.

- Data comes from data.gov.sg, which is the Singapore government's open data portal. The dataset that is downloaded is about the resale flat prices based on registration date from Jan-2017 onwards.

- Dataset is in CSV format, easily loadable into the pandas dataframe using the `pd.read_csv()` function.

- Information about the dataset can be retrieved with various pandas functions such as `df.shape`, `df.dtypes`, `df.isna().sum()`, and `df.head()`.

- As printed by df.shape, the dataset has 245973 rows and 11 columns.

- According to df.dtypes, the 11 columns are as follows:
  - month                      str
  - town                       str
  - flat_type                  str
  - block                      str
  - street_name                str
  - storey_range               str
  - floor_area_sqm         float64
  - flat_model                 str
  - lease_commence_date      int64
  - remaining_lease            str
  - resale_price           float64
  - dtype: object

- According to df.isna().sum(), there are no missing values in the dataset.


