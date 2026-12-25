import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

MODEL_PATH = Path(__file__).parent / "Polynomial_Regression.pkl"
FEATURE = "Square_Footage"
TRAIN_MIN, TRAIN_MAX = 503, 4999       # range of the dataset
INPUT_MIN, INPUT_MAX = 100, 8000       # wider, to demonstrate extrapolation
LINE_COEF, LINE_INTERCEPT = 200.55688223, 54228.5628  # Day 1 straight line


def load_model():
    try:
        with open(MODEL_PATH, "rb") as file:
            model = pickle.load(file)
        if list(model.feature_names_in_) != [FEATURE]:
            raise ValueError("Unexpected model features")
        return model
    except Exception:
        app.logger.exception("Could not load the model")
        return None


model = load_model()


def predict_many(sizes):
    """Polynomial and straight-line predictions for a list of sizes."""
    curve = model.predict(pd.DataFrame({FEATURE: sizes}))
    return [{"size": s, "poly": float(p), "line": LINE_COEF * s + LINE_INTERCEPT}
            for s, p in zip(sizes, curve)]


@app.get("/")
def home():
    return render_template_string(PAGE, lo=INPUT_MIN, hi=INPUT_MAX)


@app.get("/api/predict")
def api_predict():
    if model is None:
        return jsonify(error="The model could not be loaded."), 503
    try:
        size = float(request.args.get("size", "").strip())
    except ValueError:
        return jsonify(error="Enter a number, without commas or units."), 400
    if not math.isfinite(size) or not INPUT_MIN <= size <= INPUT_MAX:
        return jsonify(error=f"Enter a size from {INPUT_MIN} to {INPUT_MAX} sq ft."), 400
    result = predict_many([size])[0]
    result["extrapolating"] = not TRAIN_MIN <= size <= TRAIN_MAX
    return jsonify(result)


@app.get("/api/curve")
def api_curve():
    if model is None:
        return jsonify(error="The model could not be loaded."), 503
    sizes = list(range(INPUT_MIN, INPUT_MAX + 1, 100))
    return jsonify(points=predict_many(sizes), train=[TRAIN_MIN, TRAIN_MAX])


PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Polynomial Regression Explorer</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 16px; font-family: system-ui, sans-serif;
         background: #f4f5f7; color: #1f2933; line-height: 1.5; }
  main { max-width: 680px; margin: 0 auto; padding: 24px; background: #fff;
         border: 1px solid #d9dde3; border-radius: 10px; }
  h1 { margin: 0; font-size: 1.5rem; }
  input[type=number] { width: 140px; padding: 8px; font: inherit; }
  input[type=range] { width: 100%; margin: 12px 0; }
  .prices { display: flex; flex-wrap: wrap; gap: 24px; margin: 8px 0; }
  .prices strong { display: block; font-size: 1.5rem; }
  .poly { color: #1d4ed8; }  .line { color: #b45309; }
  #note { min-height: 3em; color: #8a1c1c; }
  svg { width: 100%; height: auto; }
  svg text { font-size: 13px; fill: #52606d; }
</style>
</head>
<body>
<main>
  <h1>Polynomial Regression Explorer</h1>
  <p>Drag the slider and compare a degree-5 curve with a straight line.
     Try going past the shaded training range.</p>
  <label for="size">Square footage</label>
  <input id="size" type="number" min="{{ lo }}" max="{{ hi }}" value="1500">
  <input id="slider" type="range" min="{{ lo }}" max="{{ hi }}" value="1500"
         aria-label="Square footage slider">
  <div class="prices" aria-live="polite">
    <div class="poly">Polynomial (degree 5)<strong id="poly">-</strong></div>
    <div class="line">Straight line (Day 1)<strong id="line">-</strong></div>
  </div>
  <div id="note" role="status"></div>
  <svg id="chart" viewBox="0 0 640 360" role="img"
       aria-label="Predicted price against square footage"></svg>
  <small>Blue: polynomial. Orange: straight line. Shaded: training data range.
         The vertical axis is capped, so extreme values sit on the top edge.</small>
</main>
<script>
const $ = id => document.getElementById(id);
const money = v => v.toLocaleString("en-US", {maximumFractionDigits: 0});
const X = s => 50 + (s - {{ lo }}) / ({{ hi }} - {{ lo }}) * 570;
const Y = p => 320 - Math.min(p, 3000000) / 3000000 * 300;
let latest = 0;

function draw(data) {
  const [a, b] = data.train;
  const path = key => data.points.map(p => X(p.size) + "," + Y(p[key])).join(" ");
  let svg = `<rect x="${X(a)}" y="20" width="${X(b) - X(a)}" height="300" fill="#e6edfb"/>`;
  for (let m = 0; m <= 3; m++)
    svg += `<text x="8" y="${Y(m * 1e6) + 4}">${m}M</text>`;
  for (let s = 1000; s <= {{ hi }}; s += 1000)
    svg += `<text x="${X(s) - 14}" y="342">${s}</text>`;
  svg += `<polyline points="${path("line")}" fill="none" stroke="#b45309" stroke-width="2"/>`;
  svg += `<polyline points="${path("poly")}" fill="none" stroke="#1d4ed8" stroke-width="3"/>`;
  svg += `<circle id="dotL" r="5" fill="#b45309"/><circle id="dotP" r="6" fill="#1d4ed8"/>`;
  $("chart").innerHTML = svg;
}

async function update(value) {
  const ticket = ++latest;
  let data;
  try {
    const res = await fetch("/api/predict?size=" + encodeURIComponent(value));
    data = await res.json();
  } catch { data = {error: "Could not reach the server. Please try again."}; }
  if (ticket !== latest) return;          // ignore out-of-date replies
  if (data.error) {
    $("poly").textContent = $("line").textContent = "-";
    $("note").textContent = data.error;
  } else {
    $("poly").textContent = money(data.poly);
    $("line").textContent = money(data.line);
    $("note").textContent = data.extrapolating
      ? "Outside the training data: this is extrapolation, so do not trust the estimate." : "";
  }
  for (const [id, key] of [["dotP", "poly"], ["dotL", "line"]]) {
    const dot = $(id);
    if (!dot) continue;
    dot.style.display = data.error ? "none" : "";
    if (!data.error) { dot.setAttribute("cx", X(data.size)); dot.setAttribute("cy", Y(data[key])); }
  }
}

$("slider").oninput = e => { $("size").value = e.target.value; update(e.target.value); };
$("size").oninput = e => { $("slider").value = e.target.value; update(e.target.value); };

fetch("/api/curve").then(r => r.json()).then(d => { if (d.points) draw(d); update($("size").value); })
  .catch(() => { $("note").textContent = "Could not load the chart. Refresh the page."; });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run()