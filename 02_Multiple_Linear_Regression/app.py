import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

# The file name is case-sensitive on Render (Linux)
MODEL_PATH = Path(__file__).parent / "Multiple_Linear_Regression.pkl"

# (feature name, label, minimum, maximum, whole number only, example)
# The order must match the order used in training.
FIELDS = [
    ("Square_Footage", "Square footage", 100, 100000, False, "1500"),
    ("Num_Bedrooms", "Bedrooms", 1, 20, True, "3"),
    ("Num_Bathrooms", "Bathrooms", 1, 20, True, "2"),
    ("Year_Built", "Year built", 1800, 2026, True, "2000"),
    ("Lot_Size", "Lot size", 0.1, 100, False, "2.5"),
    ("Garage_Size", "Garage size (cars)", 0, 10, True, "1"),
    ("Neighborhood_Quality", "Neighbourhood quality (1 to 10)", 1, 10, True, "5"),
]
NAMES = [field[0] for field in FIELDS]


def load_model(path):
    """Return (model, error_message)."""
    try:
        with open(path, "rb") as file:
            model = pickle.load(file)
        if list(model.feature_names_in_) != NAMES:
            raise ValueError("Model features do not match the form")
        return model, None
    except Exception:
        app.logger.exception("Could not load the model")
        return None, "The model could not be loaded. Please check the server logs."


model, model_error = load_model(MODEL_PATH)


def validate(form):
    """Return (values, list_of_errors)."""
    values, errors = {}, []
    for name, label, low, high, whole, _ in FIELDS:
        text = form.get(name, "").strip()
        if not text:
            errors.append(f"{label}: please enter a value.")
            continue
        try:
            value = float(text)
        except ValueError:
            errors.append(f"{label}: enter a number without commas or units.")
            continue
        if not math.isfinite(value) or not low <= value <= high:
            errors.append(f"{label}: enter a value from {low} to {high}.")
        elif whole and not value.is_integer():
            errors.append(f"{label}: enter a whole number.")
        else:
            values[name] = value
    return values, errors


PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>House Price Prediction</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; padding: 24px 16px; font-family: system-ui, sans-serif;
           background: #f4f5f7; color: #1f2933; line-height: 1.5; }
    main { max-width: 440px; margin: 0 auto; padding: 28px; background: #fff;
           border: 1px solid #d9dde3; border-radius: 8px; }
    h1 { margin: 0 0 8px; font-size: 1.5rem; }
    label { display: block; margin: 12px 0 4px; font-weight: 600; }
    input, button { width: 100%; padding: 10px; font: inherit; border-radius: 6px; }
    input { border: 1px solid #9aa5b1; }
    button { margin-top: 18px; border: 0; background: #1d4ed8; color: #fff; cursor: pointer; }
    .box { margin: 20px 0 0; padding: 14px; border-radius: 6px; }
    .result { background: #e8f5ec; color: #14532d; }
    .error { background: #fdecec; color: #8a1c1c; }
  </style>
</head>
<body>
  <main>
    <h1>House Price Prediction</h1>
    <p>Estimate a house price from seven details using Multiple Linear Regression.</p>
    <form method="post" action="#message" novalidate>
      {% for name, label, low, high, whole, example in fields %}
        <label for="{{ name }}">{{ label }}</label>
        <input id="{{ name }}" name="{{ name }}" type="text" inputmode="decimal"
               placeholder="e.g. {{ example }}" value="{{ entered.get(name, '') }}">
      {% endfor %}
      <button type="submit">Predict</button>
    </form>
    <div id="message">
      {% if errors %}
        <div class="box error" role="alert">
          {% for error in errors %}<div>{{ error }}</div>{% endfor %}
        </div>
      {% endif %}
      {% if price is not none %}
        <div class="box result" role="status">
          Predicted house price: <strong>{{ "{:,.2f}".format(price) }}</strong>
        </div>
      {% endif %}
    </div>
  </main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    entered, price = {}, None
    errors = [model_error] if model_error else []

    if request.method == "POST" and model is not None:
        entered = request.form
        values, errors = validate(entered)
        if not errors:
            try:
                features = pd.DataFrame([values], columns=NAMES)
                price = float(model.predict(features)[0])
                if price <= 0:
                    price = None
                    errors = ["The model cannot estimate this combination of values. "
                              "Please try more typical house details."]
            except Exception:
                app.logger.exception("Prediction failed")
                errors = ["Prediction failed. Please try again."]

    return render_template_string(PAGE, fields=FIELDS, entered=entered,
                                  price=price, errors=errors)


if __name__ == "__main__":
    app.run()