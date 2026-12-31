import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)
MODEL_PATH = Path(__file__).parent / "Elastic_Net_Regression_Model.pkl"

# name, label, min, max, step, default (ranges come from the dataset)
FEATURES = [
    ("Square_Footage", "Square footage", 503, 4999, 1, 2500),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1, 3),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1, 2),
    ("Year_Built", "Year built", 1950, 2022, 1, 1990),
    ("Lot_Size", "Lot size", 0.51, 4.98, 0.01, 2.5),
    ("Garage_Size", "Garage size (cars)", 0, 2, 1, 1),
    ("Neighborhood_Quality", "Neighbourhood quality", 1, 10, 1, 5),
]
NAMES = [f[0] for f in FEATURES]
# Coefficients from the notebook's untuned model (alpha=1.0, l1_ratio=0.5).
# It used the same training data, so the scaler and intercept are identical.
DEFAULT_COEFS = [166039.51007775, 7794.59627506, 2382.30061817, 12325.53607585,
                 19437.48607842, 5895.69921669, -390.24193307]


def load_model():
    try:
        with open(MODEL_PATH, "rb") as file:
            model = pickle.load(file)
        if list(model.feature_names_in_) != NAMES:
            raise ValueError("Unexpected model features")
        return model
    except Exception:
        app.logger.exception("Could not load the model")
        return None


model = load_model()


def validate(data):
    values = {}
    for name, label, low, high, step, _ in FEATURES:
        try:
            value = float(str(data.get(name, "")).strip())
        except ValueError:
            raise ValueError(f"{label}: enter a number.")
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{label}: enter a value from {low} to {high}.")
        if step == 1 and not value.is_integer():
            raise ValueError(f"{label}: enter a whole number.")
        values[name] = value
    return values


@app.get("/")
def home():
    return render_template_string(PAGE, features=FEATURES)


@app.get("/api/predict")
def api_predict():
    if model is None:
        return jsonify(error="The model could not be loaded."), 503
    try:
        values = validate(request.args)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    frame = pd.DataFrame([values], columns=NAMES)
    net = model.named_steps["elasticnet"]
    # Effect of each feature compared with an average training house
    effects = model.named_steps["scaler"].transform(frame)[0] * net.coef_
    z = model.named_steps["scaler"].transform(frame)[0]
    plain = [float(c * v) for c, v in zip(DEFAULT_COEFS, z)]
    return jsonify(price=float(model.predict(frame)[0]),
                   effects=[float(e) for e in effects],
                   default_price=float(net.intercept_) + sum(plain),
                   default_effects=plain)


PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Elastic Net Regression Explorer</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 16px; font-family: system-ui, sans-serif;
         background: #f4f5f7; color: #1f2933; line-height: 1.5; }
  main { max-width: 860px; margin: 0 auto; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
  section { background: #fff; border: 1px solid #d9dde3; border-radius: 10px; padding: 18px; }
  h1 { font-size: 1.5rem; margin: 0; }  h2 { font-size: 1.05rem; margin: 0 0 8px; }
  label { display: flex; justify-content: space-between; margin-top: 8px; }
  input { width: 100%; }
  #price { font-size: 2rem; font-weight: 700; color: #1d4ed8; }
  .row { display: grid; grid-template-columns: 1fr 90px 76px; gap: 8px;
         align-items: center; font-size: .85rem; margin: 5px 0; }
  .track { position: relative; height: 10px; background: #edf0f3; }
  .bar { position: absolute; height: 100%; }
  #error { color: #8a1c1c; }
</style>
</head>
<body>
<main>
  <h1>Elastic Net Regression Explorer</h1>
  <p>Change the house and compare the tuned model with the one using default settings.</p>
  <div class="grid">
    <section>
      <h2>House details</h2>
      {% for name, label, low, high, step, default in features %}
        <label for="{{ name }}">{{ label }}<output id="{{ name }}_v">{{ default }}</output></label>
        <input class="f" type="range" id="{{ name }}" min="{{ low }}" max="{{ high }}"
               step="{{ step }}" value="{{ default }}">
      {% endfor %}
    </section>
    <section>
      <h2>Predicted price</h2>
      <div id="price" aria-live="polite">-</div>
      <div id="error" role="alert"></div>
      <p>Default settings would say: <strong id="plain">-</strong></p>
      <p><label><span><input type="checkbox" id="showPlain" style="width:auto">
         Show effects from the default model</span></label></p>
      <h2>Effect compared with an average house</h2>
      <div id="bars"></div>
      <small>Tuned: alpha 0.001, l1_ratio 0.9. Default: alpha 1.0, l1_ratio 0.5.</small>
    </section>
  </div>
</main>
<script>
const $ = id => document.getElementById(id);
const inputs = [...document.querySelectorAll(".f")];
const labels = {{ features | map(attribute=1) | list | tojson }};
const money = v => Math.round(v).toLocaleString("en-US");
let data = null, ticket = 0;

function show() {
  if (!data) { $("price").textContent = $("plain").textContent = "-"; $("bars").innerHTML = ""; return; }
  $("price").textContent = money(data.price);
  $("plain").textContent = money(data.default_price);
  const effects = $("showPlain").checked ? data.default_effects : data.effects;
  const max = Math.max(1, ...data.effects.concat(data.default_effects).map(Math.abs));
  $("bars").innerHTML = effects.map((v, i) => {
    const w = Math.abs(v) / max * 50;
    return `<div class="row"><span>${labels[i]}</span><span class="track">
      <span class="bar" style="left:${v < 0 ? 50 - w : 50}%;width:${w}%;background:${v < 0 ? "#b45309" : "#15803d"}"></span>
      </span><span>${v < 0 ? "" : "+"}${money(v)}</span></div>`;
  }).join("");
}

async function update() {
  const mine = ++ticket;
  inputs.forEach(i => $(i.id + "_v").textContent = i.value);
  let reply;
  try {
    const query = new URLSearchParams(inputs.map(i => [i.id, i.value]));
    reply = await (await fetch("/api/predict?" + query)).json();
  } catch { reply = {error: "Could not reach the server. Please try again."}; }
  if (mine !== ticket) return;
  data = reply.error ? null : reply;
  $("error").textContent = reply.error || "";
  show();
}

inputs.forEach(i => i.oninput = update);
$("showPlain").onchange = show;
update();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run()