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
9. **Share** the project on LinkedIn.
    

### Regression

| Day | Algorithm |
|---|---|
| 1 | Simple Linear Regression |
| 2 | Multiple Linear Regression |
| 3 | Polynomial Regression |
| 4 | Ridge Regression |
| 5 | Lasso Regression |
| 6 | Elastic Net |

### Classification

| Day | Algorithm |
|---|---|
| 7 | Logistic Regression |
| 8 | K-Nearest Neighbors |
| 9 | Naive Bayes |
| 10 | Support Vector Machine |
| 11 | Decision Tree |

### Ensemble and advanced supervised

| Day | Algorithm |
|---|---|
| 12 | Support Vector Regression |
| 13 | Random Forest |
| 14 | Extra Trees |
| 15 | AdaBoost |
| 16 | Gradient Boosting |
| 17 | XGBoost |
| 18 | LightGBM |
| 19 | CatBoost |
| 20 | Stacking |

### Clustering

| Day | Algorithm |
|---|---|
| 21 | K-Means |
| 22 | Hierarchical Clustering |
| 23 | DBSCAN |
| 24 | Gaussian Mixture Model |
| 25 | Mean Shift |

### Dimensionality reduction, patterns and more

| Day | Algorithm |
|---|---|
| 26 | Principal Component Analysis |
| 27 | Linear Discriminant Analysis |
| 28 | Apriori |
| 29 | Isolation Forest |
| 30 | Multi-layer Perceptron |

## Tech stack

| Purpose | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Machine Learning | Scikit-learn, plus other libraries where an algorithm needs them |
| Experiments | Jupyter Notebook |
| Web app | Flask |
| Production server | Gunicorn |
| Hosting | Render |

## How models are judged

| Task | Common measures |
|---|---|
| Regression | R², MAE, RMSE |
| Classification | Accuracy, precision, recall, F1-score |
| Clustering | Silhouette score, visual inspection |

## Deploy on Render

- **Root Directory:** `Directory Name`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn app:app`
- **Environment variable:** `PYTHON_VERSION=3.12.11`

## Note

These are learning projects. Their predictions should not be used for real financial, medical or other important decisions.

## Connect

- **LinkedIn:** https://www.linkedin.com/in/aarya-ashtekar/
- **GitHub:** https://github.com/Aaryaashtekar

Suggestions and feedback are welcome. If this repository helps you, consider giving it a star.
