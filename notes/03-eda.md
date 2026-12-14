# EDA

## Prices are skewed

The average price sits above the middle one (S$[mean] vs S$[median]), because a
handful of expensive sales drag the average up. The range runs from S$140,000 to
S$1,818,000.

So the model works with log(price), not price. The log squeezes the range: a
S$100,000 miss costs the same at the cheap end as at the expensive end. Without
it, the model spends its capacity on the few luxury flats and treats ordinary
sales as noise.

## Location matters

The priciest town costs about [X]x the cheapest ([town A] at S$[a] against
[town B] at S$[b]). I compared medians, not averages, because expensive sales
pull an average upward and would exaggerate the gap.

Decision: town stays in.

## Prices rose over time

The quarterly median rose [X]% between [year] and [year], with a visibly faster
climb through 2021-22.

Decision: keep year as a feature. Split train and test by date, never at random.
A random split would let the model learn from 2024 sales while predicting 2022
ones, which is not the problem we're trying to solve.

## Size matters, but not enough

Floor area correlates [r] with price across [n] distinct sizes. Inside a single
size band prices still spread about 2x, so size explains the middle of the
distribution and not the edges.

Decision: keep floor area and flat type, knowing the two partly overlap.

## Two columns say the same thing

Remaining lease and flat age correlate at -0.95. Same information, opposite
signs.

Decision: keep remaining lease, drop flat age.

## Nothing that leaks the answer

Knowable at the point of sale: town, flat type, floor area, floor level,
remaining lease, year. Not knowable: anything computed from price.

Decision: the first model uses exactly those six columns.

## Unusual rows stay, labelled

Twelve jumbo flats (over [X] sqm) are outliers but real. They're spread across
towns, and their price per square metre is in line with everything else.

Decision: keep them with a flag rather than deleting them. Deleting them would
train the model on a market that doesn't exist.


