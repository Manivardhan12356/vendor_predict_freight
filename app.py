from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "models" / "predict_freight_model.pkl"


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        return None
    return joblib.load(MODEL_PATH)


def main():
    st.set_page_config(
        page_title="Freight prediction", page_icon="📦", layout="centered"
    )
    st.title("Vendor invoice freight prediction")
    st.caption(
        "Predicts freight from invoice dollars using the trained regression model."
    )

    model = load_model()
    if model is None:
        st.error(
            f"Model file not found at `{MODEL_PATH}`. "
            "Train first: `python train.py` from the project root."
        )
        return

    dollars = st.number_input(
        "Invoice amount (Dollars)",
        min_value=0.0,
        value=5000.0,
        step=100.0,
        format="%.2f",
    )

    if st.button("Predict freight", type="primary"):
        X = pd.DataFrame({"Dollars": [dollars]})
        pred = float(model.predict(X)[0])
        st.metric("Predicted freight", f"${pred:,.2f}")
        st.caption("Prediction is an estimate from historical vendor invoices.")


if __name__ == "__main__":
    main()
