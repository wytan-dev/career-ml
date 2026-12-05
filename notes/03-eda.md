# EDA (Exploratory Data Analysis)

## Prices are skewed 
 "The average price (S$X) is higher than the middle price (S$Y), because a small number of very expensive sales pull it up. Prices run from S$140,000 to S$1,818,000. Decision: model the logarithm of price instead of price itself."
Why the log helps: it squeezes big numbers closer together, so a S$100,000 mistake means the same at the cheap end as at the expensive end. Without it, the model obsesses over the few luxury flats and neglects the ordinary ones.

## Location matters 
quote the town ratio and name the cheapest and priciest towns. Add: "I compared middle prices, not averages, because averages get dragged upward by expensive sales." Decision: keep town as a feature.

## Prices rose over time 
 quote the quarterly ratio and mention the faster climb around 2021–22 if you see it. Decision: keep the year as a feature, and when splitting data into "practice" and "test" sets, split by date — not randomly.

## Size matters, but not enough 
 quote the size-vs-price correlation, the number of distinct floor sizes, and the 2× spread within one size band. Decision: keep both size and flat type, understanding they partly overlap.

## Two columns tell the same story 
 quote the −0.95. Decision: keep remaining lease, drop flat age.

## Nothing that gives away the answer 
 list what's safe (town, flat type, size, floor level, remaining lease, year — all knowable when someone sells) and what's not (anything computed from price). Decision: name the exact six columns your first model will use.

## Unusual rows are labelled, not deleted 
 the 12 jumbo flats, why you believe they're real (spread across towns, sane prices per square metre), and that you kept them with a label.



