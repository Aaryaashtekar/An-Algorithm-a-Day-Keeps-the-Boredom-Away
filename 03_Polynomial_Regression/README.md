# Day 3: Polynomial Regression

An interactive Flask app that compares a degree-5 polynomial curve with a straight line for predicting house price from square footage.

**Live demo:** https://an-algorithm-a-day-keeps-the-boredom.onrender.com/

## How the algorithm works? 

Polynomial Regression is a supervised learning method for predicting continuous values when the relationship may be curved. It adds powers of the input as new features:

`y = b0 + b1x + b2x² + ... + bnxⁿ`

It is still linear regression underneath, because the equation is linear in its coefficients. Least squares finds the coefficients.

| Degree | Model |
|---|---|
| Too low | May underfit and miss the pattern |
| Suitable | Captures the general pattern |
| Too high | May overfit and behave wildly outside the data |d

## Dataset and Evaluation

- **Dataset:** https://www.kaggle.com/datasets/prokshitha/home-value-insights

| Metric | Simple Linear Regression (Day 1) | Multiple Linear Regression (Day 2) | Polynomial Linear Regression (Day 3) |
|---|---|---|---|
| R² | 0.983 |0.998 | 0.979 |
| RMSE | 32,886 | 10,071 |36,823 |
| MAE | 27180 | 8,175 |30,168 |

## What I learned

- **More complexity did not help.** The straight line scored better on this nearly linear data.
- **Extrapolation is risky.** At 8,000 sq ft the curve predicts about 11.8 million, against 1.7 million for the line.
- **Scaling matters.** Unscaled high powers made the fit numerically unstable (effective rank 3 of 5).

## Limitations 
- A higher degree can overfit and doesn't guarantee better results: my degree-5 model scored slightly worse than the straight line.
- Predictions outside the training range can be wildly unrealistic.