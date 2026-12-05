# Baseline

## Target

The baseline target of the model is the logarithm of price, as discussed in the EDA. This transformation helps to normalize the distribution of prices and mitigate the influence of outliers. 

 Decision: fit on log1p(resale_price); report all errors in S$ after converting back.

## Split

The dataset split will be done in a basis of 80% for training and the last 20% for testing against, that will ensure that the model is evaluating the data correctly and not overfitting to the training data. The split will be done chronologically to respect the time series nature of the data, ensuring that the model is trained on past data and tested on future data.

 Decision: split by date, with the last 20% of the data reserved for testing.

## Metrics

MAEW (Mean Absolute Error in W dollars) will be used as the primary evaluation metric for the model. This metric provides a clear understanding of the average error in the predictions, making it easier to interpret the model's performance in terms of actual currency. RMSE (Root Mean Squared Error) will also be reported to provide additional insight into the model's performance, particularly in terms of how it handles larger errors.

 Decision: report MAEW and RMSE, with MAEW as the primary metric. and RSME with log1p(resale_price) to compare with MAEW.

## Baselines

Baseline 0 - Always predict middle price for the town, this should serve as the simplest benchmark for the model to beat.

Baseline 1 - Lookup Town and flat type, and predict the median price for that combination. This baseline leverages the relationship between location and flat type with price, providing a more informed prediction than Baseline 0.

Baseline 2 - The simple model that uses floor level, size, remaining lease , year and flat type to predict the price. This model incorporates multiple features that have been identified as significant in the EDA, allowing for a more nuanced prediction of prices.

Decision: Implement 0 and 1 first, then using the results implement and evaluate Baseline 2 against the first two baselines. The goal is to establish a clear understanding of how each baseline performs and to identify areas for improvement in the final model. It should be better by a measurable margin of 5% to be considered a success.

## What "good results" look like

After implementing baseline 0 and 1, the linear model (baseline 2) should be able to improve on the lookup table by at least 5%, if not it will be considered a failure and the model will need to be re-evaluated for potential improvements. The goal is to achieve a significant reduction in error metrics, demonstrating that the model is effectively capturing the underlying patterns in the data and providing more accurate predictions than the simpler baselines.

## Known Risks

- Year as a feature my cause the model to extrapolate poorly if the test set contains years not seen in the training set. This could lead to inaccurate predictions for future years, as the model may not have learned the underlying trends and patterns associated with those years. Worth considering to leave year out of the model to see if it will improve the performance. 

- High-detail location have many distinct values which will overcomplicate the model and lead to overfitting and may dilute the importance of other features. It is important to carefully consider the level of detail in the location feature and potentially aggregate or simplify it to avoid these issues.

## Next Steps

Build baseline 0 and 1 first and then print the valuies into experiments.csv. This allows for tracking and easy comparison of the results from each baseline and future iterations of models.