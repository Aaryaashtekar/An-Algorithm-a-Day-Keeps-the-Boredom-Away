# Day 2: Multiple Linear Regression

A Flask web app that estimates a house price from seven details, using a model I trained with scikit-learn.

**Live demo:** https://an-algorithm-a-day-keeps-the-boredom-away-gl83.onrender.com/#message

## How the algorithm works? 

Multiple Linear Regression predicts an output from several inputs. Each input gets a coefficient, which shows how much the prediction changes when that input rises by one unit and the others stay the same.

`Price = intercept + b1×x1 + b2×x2 + ... + b7×x7`

## Model coefficients

| Feature | Change in price per unit |
|---|---|
| `Square_Footage` | +199.51 |
| `Num_Bedrooms` | +10,225.21 |
| `Num_Bathrooms` | +8,208.44 |
| `Year_Built` | +993.54 |
| `Lot_Size` | +14,885.40 |
| `Garage_Size` | +5,146.15 |
| `Neighborhood_Quality` | +115.07 |

**Intercept:** -2,010,567.86

The coefficients use different units, so their sizes should not be compared directly to rank importance.

## Dataset and Evaluation

- **Dataset:** https://www.kaggle.com/datasets/prokshitha/home-value-insights

| Metric | Simple Linear Regression (Day 1) | Multiple Linear Regression (Day 2) |
|---|---|---|
| R² | 0.983 | 0.998 |
| RMSE | 32,886 | 10,071 |
| MAE | 27180 | 8,175 |

Adding more features reduced RMSE by about 69%. These scores are very high, so don't expect the same on real housing data.

## What I learned
- **Adding useful features improved the model**, with RMSE falling from about 32,886 to 10,071.
- Each coefficient shows the effect of one feature while the others are held fixed.
- **A bigger coefficient doesn't mean a more important feature**, because the features use different units.

## Limitations
This is a learning project, not a property valuation tool. Unusual input combinations can give unrealistic results.