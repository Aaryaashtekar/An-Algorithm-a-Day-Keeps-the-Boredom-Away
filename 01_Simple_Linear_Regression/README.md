# Day 1: Simple Linear Regression

A Flask web app that estimates a house price from its square footage, using a model I trained with scikit-learn.

**Live demo:** https://an-algorithm-a-day-keeps-the-boredom-away-vcem.onrender.com

## How the algorithm works

Simple Linear Regression fits a straight line that best describes the relationship between one input and one output. It picks the line with the smallest sum of squared differences between actual and predicted values.

The line learned by this model:

`House_Price = 200.5569 × Square_Footage + 54228.5628`

Each extra square foot adds about 200.56 to the predicted price.

## Model details

| Item | Value |
|---|---|
| Input | `Square_Footage` |
| Output | `House_Price` |
| Algorithm | `LinearRegression` |
| scikit-learn | 1.6.1 |

## Dataset and Evaluation

- **Dataset:** https://www.kaggle.com/datasets/prokshitha/home-value-insights

| Metric | Simple Regression (Day 1) |
|---|---|
| R² | 0.983 |
| RMSE | 32,886 |
| MAE | 27180 |

## What I Learned 

- **One feature can explain a lot:** square footage alone gave an R² of about 0.983.
- **The model is easy to interpret**, as each extra square foot adds about 200.56 to the predicted price.
- MAE (about 27,180) and RMSE (about 32,886) show the size of prediction errors, which R² alone doesn't.

## Limitations
The model uses size only. It ignores location, age, condition and other factors, so treat the result as a learning example, not a real valuation.