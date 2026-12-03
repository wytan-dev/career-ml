# EDA (Exploratory Data Analysis)

Exploratory data analysis is the process of analyzing and summarizing data to understand its main characteristics and identify patterns, trends, and relationships.

1. What shape is my target variable, and is it skewed?
2. Which features actually move the target?
3. What's wrong with the data (errors, oddities, leakage)?
4. What decisions does that force me to make?

In the context of HDB data, EDA can help us understand the distribution of resale prices, the relationship between floor area and price, and how these variables vary across different flat types and locations.

Target right-skewed: The resale price of HDB flats is likely to be right-skewed, meaning that there are a few flats with very high prices that pull the mean to the right. This can be visualized using a histogram or boxplot. Making use of log1p transformation can help normalize the distribution and make it easier to analyze.

Median price by town span ~2x - location is the second most important factor after floor area. We can group the data by town and calculate the median resale price for each town. This can be visualized using a bar chart or boxplot to compare the prices across different towns.

Clear upwards trend in resale prices over time - we can group the data by month or quarter and calculate the median resale price for each time period. This can be visualized using a line chart to show how prices have changed over time.

floor area is the strongest predictor of resale price - we can create a scatter plot of floor area versus resale price to visualize the relationship between these two variables. We can also calculate the correlation coefficient to quantify the strength of the relationship.

flat age vs remaining lease - recommended to keep remaining lease as the feature as that is the more direct measure of the flat's true value. 

Leakage dropped price-per-sqm - this feature is derived from resale price and floor area, so it can introduce leakage into the model. We should avoid using this feature in our analysis.

