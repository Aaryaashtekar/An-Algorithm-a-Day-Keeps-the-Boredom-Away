# An Algorithm a Day Keeps Boredom Away!

> 30 days. 30 Machine Learning algorithms. 30 beginner-friendly projects.

## About

I'm a Computer Engineering graduate learning Machine Learning and Data Science. This repository is my learning-in-public journey: I study one algorithm, build a model with it, turn that model into a web app and share what I learned.

## Goals

- Understand how each algorithm works.
- Build and evaluate my own models in Python.
- Turn trained models into working Flask apps.
- Deploy the apps online.
- Document the journey on GitHub and LinkedIn.

## Daily workflow

1. **Learn** the idea behind the algorithm, its strengths and its limits.
2. **Explore** the dataset with EDA.
3. **Preprocess** the data.
4. **Train and evaluate** the model in a Jupyter Notebook.
5. **Save** the model as a `.pkl` file.
6. **Build** a simple Flask app with input validation.
7. **Test** it locally.
8. **Deploy** it on Render.

### Regression

| Day | Algorithm | Status |
|---|---|---|
| 1 | Simple Linear Regression | [Completed](https://an-algorithm-a-day-keeps-the-boredom-away-vcem.onrender.com) |
| 2 | Multiple Linear Regression | [Completed](https://an-algorithm-a-day-keeps-the-boredom-away-gl83.onrender.com/#message) |
| 3 | Polynomial Regression | [Completed](https://an-algorithm-a-day-keeps-the-boredom.onrender.com/) |
| 4 | Ridge Regression | [Completed](https://an-algorithm-a-day-keeps-the-boredom-4v3o.onrender.com/) |
| 5 | Lasso Regression | [Completed](https://an-algorithm-a-day-keeps-the-boredom-3ufn.onrender.com/) |
| 6 | Elastic Net | Planned |

### Classification

| Day | Algorithm | Status |
|---|---|---|
| 7 | Logistic Regression | Planned |
| 8 | K-Nearest Neighbors | Planned |
| 9 | Naive Bayes | Planned |
| 10 | Support Vector Machine | Planned |
| 11 | Decision Tree | Planned |

### Ensemble and advanced supervised

| Day | Algorithm | Status |
|---|---|---|
| 12 | Support Vector Regression | Planned |
| 13 | Random Forest | Planned |
| 14 | Extra Trees | Planned |
| 15 | AdaBoost | Planned |
| 16 | Gradient Boosting | Planned |
| 17 | XGBoost | Planned |
| 18 | LightGBM | Planned |
| 19 | CatBoost | Planned |
| 20 | Stacking | Planned |

### Clustering

| Day | Algorithm | Status |
|---|---|---|
| 21 | K-Means | Planned |
| 22 | Hierarchical Clustering | Planned |
| 23 | DBSCAN | Planned |
| 24 | Gaussian Mixture Model | Planned |
| 25 | Mean Shift | Planned |

### Dimensionality reduction, patterns and more

| Day | Algorithm | Status |
|---|---|---|
| 26 | Principal Component Analysis | Planned |
| 27 | Linear Discriminant Analysis | Planned |
| 28 | Apriori | Planned |
| 29 | Isolation Forest | Planned |
| 30 | Multi-layer Perceptron | Planned |

## Tech stack

| Purpose | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Machine Learning | Scikit-learn, plus other libraries where an algorithm needs them |
| Experiments | Google Colab |
| Web app | Flask |
| Production server | Gunicorn |
| Hosting | Render |

## How models are judged

| Task | Common measures |
|---|---|
| Regression | R², MAE, RMSE |
| Classification | Accuracy, precision, recall, F1-score |
| Clustering | Silhouette score, visual inspection |

## Project files

- `app.py`: the Flask application
- `requirements.txt`: the dependencies
- `XYZ_Model.pkl`: the trained model 

## Deploy on Render

- **Root Directory:** `01-Simple-Linear-Regression`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn app:app`
- **Environment variable:** `PYTHON_VERSION=3.12.11`

## Note

These are learning projects. Their predictions should not be used for real financial, medical or other important decisions.

## Connect

- **LinkedIn:** https://www.linkedin.com/in/aarya-ashtekar/
- **GitHub:** https://github.com/Aaryaashtekar

Suggestions and feedback are welcome. If this repository helps you, consider giving it a star.
