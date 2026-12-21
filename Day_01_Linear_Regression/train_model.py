import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

BASE = Path(__file__).parent

df = pd.read_csv(BASE / "dataset" / "tips.csv")
X = df[["total_bill"]]
y = df["tip"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
r2 = r2_score(y_test, y_pred)

cv = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2")

metrics = {
    "mae": float(mae),
    "rmse": rmse,
    "r2_test": float(r2),
    "cv_mean_r2": float(cv_scores.mean()),
    "slope": float(model.coef_[0]),
    "intercept": float(model.intercept_),
    "n_rows": int(len(df)),
    "bill_min": float(df["total_bill"].min()),
    "bill_max": float(df["total_bill"].max()),
}

(BASE / "model").mkdir(exist_ok=True)
joblib.dump(model, BASE / "model" / "linear_model.joblib")
(BASE / "model" / "metrics.json").write_text(json.dumps(metrics, indent=2))

print("scikit-learn version:", sklearn.__version__)
print(json.dumps(metrics, indent=2))