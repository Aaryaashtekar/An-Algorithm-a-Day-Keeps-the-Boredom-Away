# Day 1: House Price Prediction (Simple Linear Regression)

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

## Dataset and evaluation

- **Dataset:** https://www.kaggle.com/datasets/prokshitha/home-value-insights
- **R² score:** 0.9832220818502722
- **MAE:** _add from your notebook_
- **RMSE:** 32885.94185570303

## Project files

- `app.py`: the Flask application
- `requirements.txt`: the dependencies
- `Linear_Regression.pkl`: the trained model

## Deploy on Render

- **Root Directory:** `01-Simple-Linear-Regression`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn app:app`
- **Environment variable:** `PYTHON_VERSION=3.12.11`

## Limitations

The model uses size only. It ignores location, age, condition and other factors, so treat the result as a learning example, not a real valuation.
