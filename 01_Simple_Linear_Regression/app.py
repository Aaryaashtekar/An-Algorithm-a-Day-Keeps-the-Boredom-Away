import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

# The file name is case-sensitive on Render (Linux)
MODEL_PATH = Path(__file__).parent / "Linear_Regression.pkl"
MAX_SQFT = 100_000  # sanity limit to catch typing mistakes


def load_model(path):
    """Return (model, error_message)."""
    try:
        with open(path, "rb") as file:
            model = pickle.load(file)
        if list(model.feature_names_in_) != ["Square_Footage"]:
            raise ValueError("Model does not expect Square_Footage")
        return model, None
    except Exception:
        app.logger.exception("Could not load the model")
        return None, "The model could not be loaded. Please check the server logs."


model, model_error = load_model(MODEL_PATH)


def validate(text):
    """Return (square_footage, error_message)."""
    if not text:
        return None, "Please enter the square footage."
    try:
        value = float(text)
    except ValueError:
        return None, "Enter a number only, without commas or units (e.g. 1500)."
    if not math.isfinite(value):
        return None, "Enter a normal, finite number."
    if value <= 0:
        return None, "Square footage must be greater than 0."
    if value > MAX_SQFT:
        return None, f"Square footage cannot be more than {MAX_SQFT:,}."
    return value, None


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
    main { max-width: 440px; margin: 40px auto; padding: 28px; background: #fff;
           border: 1px solid #d9dde3; border-radius: 8px; }
    h1 { margin: 0 0 8px; font-size: 1.5rem; }
    p { margin: 0 0 20px; }
    label { display: block; margin-bottom: 6px; font-weight: 600; }
    input, button { width: 100%; padding: 12px; font: inherit; border-radius: 6px; }
    input { border: 1px solid #9aa5b1; }
    button { margin-top: 14px; border: 0; background: #1d4ed8; color: #fff; cursor: pointer; }
    .box { margin: 20px 0 0; padding: 14px; border-radius: 6px; }
    .result { background: #e8f5ec; color: #14532d; }
    .error { background: #fdecec; color: #8a1c1c; }
  </style>
</head>
<body>
  <main>
    <h1>House Price Prediction</h1>
    <p>Estimate a house price from its size using Simple Linear Regression.</p>
    <form method="post" novalidate>
      <label for="sqft">Square footage</label>
      <input id="sqft" name="square_footage" type="text" inputmode="decimal"
             placeholder="e.g. 1500" value="{{ entered }}">
      <button type="submit">Predict</button>
    </form>
    {% if error %}<div class="box error" role="alert">{{ error }}</div>{% endif %}
    {% if price is not none %}
      <div class="box result" role="status">
        Predicted house price: <strong>{{ "{:,.2f}".format(price) }}</strong>
      </div>
    {% endif %}
  </main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    entered, price, error = "", None, model_error

    if request.method == "POST" and model is not None:
        entered = request.form.get("square_footage", "").strip()
        value, error = validate(entered)
        if error is None:
            try:
                features = pd.DataFrame({"Square_Footage": [value]})
                price = float(model.predict(features)[0])
            except Exception:
                app.logger.exception("Prediction failed")
                error = "Prediction failed. Please try again."

    return render_template_string(PAGE, entered=entered, price=price, error=error)


if __name__ == "__main__":
    app.run()