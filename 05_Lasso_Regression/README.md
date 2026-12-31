# Day 5: House Price Prediction (Lasso Regression)

An interactive Flask app that predicts house prices and shows how a stronger L1 penalty removes features.

**Live demo:** _add your Render link_

## How the algorithm works

Lasso (Least Absolute Shrinkage and Selection Operator) is linear regression with an L1 penalty. scikit-learn minimises:

`(1 / 2n) × sum of squared errors + alpha × sum of |coefficients|`

A larger `alpha` shrinks coefficients, and can make some exactly zero, which removes those features.

| | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | Squared coefficients | Absolute coefficients |
| Feature selection | No | Yes |


## Model coefficients (standardised features)


| Feature | Coefficient |
|---|---|
| `Square_Footage` | +249,778.33 |
| `Year_Built` | +20,650.78 |
| `Lot_Size` | +19,079.31 |
| `Num_Bedrooms` | +14,515.23 |
| `Num_Bathrooms` | +6,686.92 |
| `Garage_Size` | +4,210.79 |
| `Neighborhood_Quality` | +325.60 |

Each value is the price change for a one standard deviation increase, with the others held fixed.

## Dataset and Evaluation

- **Dataset:** https://www.kaggle.com/datasets/prokshitha/home-value-insights

| Metric | Simple Linear Regression (Day 1) | Multiple Linear Regression (Day 2) | Polynomial Linear Regression (Day 3) | Ridge Regression (Day 4) | Lasso Rigression (Day 5)

|---|---|---|---|---|---|

| R² | 0.983 | 0.998 | 0.979 | 0.998 | 0.998 |
| RMSE | 32,886 | 10,071 |36,823 | 10,071 | 10,072 |
| MAE |27180 | 8,175 |30,168 | 8,175 | 8,176 |

## What I learned

- At the best `alpha`, Lasso kept all seven features: none was removed.
- A penalty of 10 is tiny beside coefficients in the thousands, so results match Ridge closely.
- Lasso can select features, but it does not have to.

## Limitations
This is a learning project, not a property valuation tool. The scores are unusually high for house price data.