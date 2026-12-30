from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "notebooks" / "XGB_Model.pkl"

st.set_page_config(page_title="Spam Prediction", page_icon="📧", layout="wide")
st.title("📧 Spam Prediction")
st.write(
    "Classify records using the numeric features from the project's "
    "spam-detection dataset. This app follows the feature schema and "
    "trained XGBoost pipeline saved by the notebook."
)

@st.cache_resource
def load_bundle():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"{MODEL_PATH.name} is missing. Run the training notebook and "
            "place its generated XGB_Model.pkl file in this repository folder."
        )
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or not {"model", "columns"}.issubset(bundle):
        raise ValueError("XGB_Model.pkl must contain a dictionary with 'model' and 'columns'.")
    columns = list(bundle["columns"])
    if not columns:
        raise ValueError("The saved model feature list is empty.")
    return bundle["model"], columns

try:
    model, model_columns = load_bundle()
except Exception as exc:
    st.error("The trained spam model is not ready for inference.")
    st.warning(str(exc))
    st.stop()

st.caption(f"Loaded model: {type(model).__name__} · Expected features: {len(model_columns)}")

def prepare_features(frame):
    missing = [name for name in model_columns if name not in frame.columns]
    if missing:
        raise ValueError("Missing required features: " + ", ".join(missing))
    features = frame.loc[:, model_columns].copy()
    for name in model_columns:
        features[name] = pd.to_numeric(features[name], errors="coerce")
    if features.isna().any().any():
        bad = features.columns[features.isna().any()].tolist()
        raise ValueError("Missing or non-numeric values in: " + ", ".join(bad))
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Feature values must be finite numbers.")
    return features

single_tab, batch_tab = st.tabs(["Single prediction", "Batch CSV prediction"])

with single_tab:
    st.subheader("Enter feature values")
    with st.form("single_spam_form"):
        cols = st.columns(3)
        values = {}
        for index, name in enumerate(model_columns):
            with cols[index % 3]:
                values[name] = st.number_input(name, value=0.0, format="%.6f", key=f"single_{name}")
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)
    if submitted:
        try:
            X = prepare_features(pd.DataFrame([values]))
            prediction = model.predict(X)[0]
            st.subheader("Prediction")
            is_spam = str(prediction).strip().lower() in {"1", "spam", "true"}
            if is_spam:
                st.error("Predicted class: SPAM")
            else:
                st.success("Predicted class: NOT SPAM")
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(X)[0]
                classes = list(model.classes_)
                positive = [i for i, label in enumerate(classes) if str(label).strip().lower() in {"1", "spam", "true"}]
                if positive:
                    st.metric("Spam probability", f"{float(probabilities[positive[0]]) * 100:.2f}%")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

with batch_tab:
    st.subheader("Upload a CSV")
    template = pd.DataFrame(columns=model_columns)
    st.download_button(
        "Download CSV template",
        template.to_csv(index=False).encode("utf-8"),
        file_name="spam_prediction_template.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="spam_batch")
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            if batch.empty:
                raise ValueError("The uploaded CSV contains no records.")
            X = prepare_features(batch)
            st.dataframe(batch.head(), use_container_width=True)
            if st.button("Predict all rows", type="primary"):
                predictions = model.predict(X)
                results = batch.copy()
                results["Predicted_is_spam"] = predictions
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(X)
                    classes = list(model.classes_)
                    positive = [i for i, label in enumerate(classes) if str(label).strip().lower() in {"1", "spam", "true"}]
                    if positive:
                        results["Spam_Probability_Percent"] = np.round(probabilities[:, positive[0]] * 100, 2)
                st.success(f"Processed {len(results):,} records.")
                st.dataframe(results, use_container_width=True)
                st.download_button(
                    "Download predictions",
                    results.to_csv(index=False).encode("utf-8"),
                    file_name="spam_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not process the uploaded CSV: {exc}")
