import streamlit as st
import pandas as pd
import joblib
import os
import json

DATA_PATH = "loan.csv"
MODELS_DIR = "models"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_scores():
    path = os.path.join(MODELS_DIR, "scores.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_resource
def load_sklearn_model(name):
    path = os.path.join(MODELS_DIR, f"{name}.joblib")
    return joblib.load(path)


@st.cache_resource
def load_tf_model():
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "TensorFlow"))
        pre = joblib.load(os.path.join(MODELS_DIR, "preprocessor_tf.joblib"))
        return model, pre
    except Exception:
        return None, None


def main():
    st.title("Loan Approval Prediction")

    df = load_data()
    scores = load_scores()

    st.sidebar.header("Model selection")
    options = list(scores.keys()) or ["LogisticRegression"]
    model_name = st.sidebar.selectbox("Choose model", options=options)

    st.sidebar.header("Model accuracies")
    for k, v in scores.items():
        st.sidebar.write(f"{k}: {v:.3f}")

    st.header("Applicant information")

    # Build form fields from dataframe columns
    sample = df.drop(columns=["Loan Approved"]).iloc[0]
    form = st.form(key="input_form")

    inputs = {}
    for col in sample.index:
        if df[col].dtype == 'int64' or df[col].dtype == 'float64':
            val = form.number_input(col, value=float(sample[col]))
            inputs[col] = val
        else:
            opts = sorted(df[col].dropna().unique().tolist())
            val = form.selectbox(col, options=opts, index=0)
            inputs[col] = val

    submitted = form.form_submit_button("Predict")
    if submitted:
        X = pd.DataFrame([inputs])
        if model_name == "TensorFlow":
            model, pre = load_tf_model()
            if model is None:
                st.error("TensorFlow model or preprocessor not available. Please train `train_tf.py` first.")
                return
            X_t = pre.transform(X)
            pred_prob = model.predict(X_t)[0][0]
            pred = int(pred_prob >= 0.5)
            st.subheader("Prediction")
            st.write("Loan Approved:", pred)
            st.write(f"Probability of approval: {pred_prob:.3f}")
        else:
            model = load_sklearn_model(model_name)
            pred = model.predict(X)[0]
            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X)[0][1]
            st.subheader("Prediction")
            st.write("Loan Approved:", int(pred))
            if proba is not None:
                st.write(f"Probability of approval: {proba:.3f}")


if __name__ == "__main__":
    main()
