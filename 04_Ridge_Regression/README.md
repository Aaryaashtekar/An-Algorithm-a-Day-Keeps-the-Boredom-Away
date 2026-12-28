# Day 4: Ridge Regression

An interactive Flask app that predicts house prices and shows how each feature moves the price above or below an average house.

**Live demo:** https://an-algorithm-a-day-keeps-the-boredom-4v3o.onrender.com/

## How the algorithm works?

Ridge Regression is linear regression with an L2 penalty. It minimises:

`sum of squared errors + alpha × sum of squared coefficients`

A larger `alpha` shrinks coefficients toward zero, which helps when features are strongly correlated or the model overfits. It does not normally make coefficients exactly zero. Features should be scaled first, so the penalty treats them fairly.

## Model coefficients

| Feature | Coefficient |
|---|---|
| `Square_Footage` | +249,787.60 |
| `Num_Bedrooms` | +14,524.70 |
| `Num_Bathrooms` | +6,695.89 |
| `Year_Built` | +20,662.09 |
| `Lot_Size` | +19,088.13 |
| `Garage_Size` | +4,219.46 |
| `Neighborhood_Quality` | +335.24 |

**Intercept:** 618,576.05

Features are standardised, so each coefficient is the price change for a **one standard deviation** increase, with the others held fixed. They are not comparable to the Day 2 per-unit coefficients. The intercept is the prediction for a house with average values.

## Dataset and Evaluation

- **Dataset:** https://www.kaggle.com/datasets/prokshitha/home-value-insights

| Metric | Simple Linear Regression (Day 1) | Multiple Linear Regression (Day 2) | Polynomial Linear Regression (Day 3) | Ridge Regression (Day 4) |
|---|---|---|---|---|
| R² | 0.983 | 0.998 | 0.979 | 0.998 |
| RMSE | 32,886 | 10,071 |36,823 | 10,071 |
| MAE |27180 | 8,175 |30,168 | 8,175 |

## What I learned

- **Ridge did not improve the result.** The best `alpha` was the smallest one tried, so the penalty was almost switched off.
- **Scaling matters.** It lets the penalty treat features fairly.
- **Square footage has the strongest effect** in this model, far above the other features.

## Limitations
This is a learning project, not a property valuation tool. It ignores location and market changes, and the scores are unusually high for house price data.