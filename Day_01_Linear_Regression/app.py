from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE = Path(__file__).parent

st.set_page_config(page_title="Restaurant Tip Predictor", page_icon="🍽️")


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model" / "linear_model.joblib")


@st.cache_data
def load_assets():
    metrics = json.loads((BASE / "model" / "metrics.json").read_text())
    data = pd.read_csv(BASE / "dataset" / "tips.csv")
    return metrics, data


st.title("🍽️ Restaurant Tip Predictor")
st.write(
    "Enter the total bill, and a Linear Regression model estimates the "
    "tip based on past restaurant bills."
)

try:
    model = load_model()
    metrics, data = load_assets()
except Exception as e:
    st.error(f"Could not load the model files: {e}")
    st.stop()

bill = st.number_input(
    "Total bill amount ($)",
    min_value=0.0,
    max_value=1000.0,
    value=None,
    step=1.0,
    placeholder="e.g. 25.50",
)

if st.button("Predict tip"):
    if bill is None:
        st.warning("Please enter the total bill first.")
    elif bill <= 0:
        st.warning("The bill must be greater than 0.")
    else:
        try:
            raw = float(model.predict(pd.DataFrame({"total_bill": [bill]}))[0])
            pred = max(raw, 0.0)

            st.metric("Predicted tip", f"${pred:.2f}")
            st.caption(f"That is about {pred / bill * 100:.1f}% of the bill.")

            lo, hi = metrics["bill_min"], metrics["bill_max"]
            if bill < lo or bill > hi:
                st.warning(
                    f"The training data only has bills from ${lo:.2f} to ${hi:.2f}. "
                    "Predictions outside that range are less reliable."
                )

            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(data["total_bill"], data["tip"], alpha=0.5, label="Training data")
            xs = np.linspace(0, max(hi, bill) + 5, 100)
            ax.plot(xs, model.predict(pd.DataFrame({"total_bill": xs})),
                    color="red", label="Regression line")
            ax.scatter([bill], [pred], color="green", s=120, zorder=5, label="Your input")
            ax.set_xlabel("Total bill ($)")
            ax.set_ylabel("Tip ($)")
            ax.legend()
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

with st.expander("How does this work?"):
    st.write(
        "**Algorithm:** Linear Regression draws the straight line that makes "
        "the total squared error between predicted and actual tips as small as possible."
    )
    st.write(
        f"**Learned line:** tip = {metrics['slope']:.3f} x bill + {metrics['intercept']:.3f}"
    )
    st.write("**Test-set results from my notebook:**")
    st.write(f"- MAE: {metrics['mae']:.3f}")
    st.write(f"- RMSE: {metrics['rmse']:.3f}")
    st.write(f"- R²: {metrics['r2_test']:.3f}")
    st.write(f"- 5-fold cross-validation mean R²: {metrics['cv_mean_r2']:.3f}")
    st.caption(
        f"Trained on {metrics['n_rows']} restaurant bills using one input only. "
        "This is a learning demo, not financial or etiquette advice."
    )