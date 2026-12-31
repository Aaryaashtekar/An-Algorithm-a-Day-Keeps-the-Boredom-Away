# Day 6: House Price Prediction (Elastic Net Regression)

An interactive Flask app that predicts house prices and compares a tuned Elastic Net model with one using default settings.

**Live demo:** _add your Render link_

## How the algorithm works

Elastic Net is linear regression with both L1 (Lasso) and L2 (Ridge) penalties. scikit-learn minimises:

`(1/2n) × squared errors + alpha × l1_ratio × Σ|w| + 0.5 × alpha × (1 − l1_ratio) × Σw²`

- `alpha`: overall penalty strength
- `l1_ratio`: the mix (1 is pure Lasso, values near 0 behave like Ridge)

## Dataset and Evaluation

- **Dataset:** https://www.kaggle.com/datasets/prokshitha/home-value-insights

| Metric | Default (alpha 1.0, l1_ratio 0.5) | Tuned |
|---|---|---|
| R² | 0.883 | 0.998 |
| RMSE | 86,865 | 10,075 |
| MAE | 75,138 | 8,180 |

## All projects so far

| Day | Algorithm | R² | RMSE | MAE |
|---|---|---|---|---|
| 1 | Simple Linear | 0.983 | 32,886 | 27,180 |
| 2 | Multiple Linear | 0.998 | 10,071 | 8,175 |
| 3 | Polynomial | 0.979 | 36,823 | 30,168 |
| 4 | Ridge | 0.998 | 10,071 | 8,175 |
| 5 | Lasso | 0.998 | 10,072 | 8,176 |
| 6 | Elastic Net | 0.998 | 10,075 | 8,180 |

## What I learned

- Default settings penalised this model far too heavily.
- Tuning almost removed the penalty, giving results close to Multiple Linear Regression.
- All seven features were kept in the tuned model.

## Limitations
This is a learning project, not a property valuation tool. The scores are unusually high for house price data.