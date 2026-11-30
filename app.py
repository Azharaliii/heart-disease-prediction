"""Heart Disease Risk Screening: Streamlit app
Run locally:  streamlit run app.py
Needs heart_model.pkl in the same folder (created by the notebook).
Educational project only. NOT a medical device.
"""
import pickle
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

# Older scikit-learn versions serialized this internal class. Register it when
# loading bundles created with that version so the app works in newer releases.
try:
    import sklearn.compose._column_transformer as column_transformer

    if not hasattr(column_transformer, "_RemainderColsList"):
        column_transformer._RemainderColsList = type(
            "_RemainderColsList", (list,), {}
        )
except ImportError:
    pass

st.set_page_config(page_title="Heart Disease Risk Screening", page_icon="❤️", layout="centered")

MODEL_PATH = Path(__file__).parent / "heart_model.pkl"


@st.cache_resource
def load_bundle():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)


if not MODEL_PATH.exists():
    st.error("heart_model.pkl not found. Put it in the same folder as app.py.")
    st.stop()

bundle = load_bundle()
model = bundle["model"]
threshold = bundle["threshold"]
features = bundle["features"]
ranges = bundle.get("ranges", {})
metrics = bundle.get("metrics", {})

# ---------------- Header ----------------
st.title("❤️ Heart Disease Risk Screening")
st.caption("Enter routine medical measurements. The model estimates the chance of heart disease "
           "and flags patients who should get a proper check-up.")
st.warning("Learning project. This is **not** a medical device and must **not** be used to diagnose anyone. "
           "If you are worried about your health, see a doctor.")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("About the model")
    st.write(f"**Model:** {bundle.get('model_name', 'Unknown')}")
    st.write(f"**Decision threshold:** {threshold:.2f}")
    st.caption("Threshold is lowered from 0.50 on purpose, so fewer sick patients are missed "
               "(more false alarms are accepted).")
    if metrics:
        st.subheader("Test-set results")
        c1, c2 = st.columns(2)
        c1.metric("ROC-AUC", metrics.get("roc_auc", "-"))
        c2.metric("Recall", metrics.get("recall", "-"))
        c1.metric("Precision", metrics.get("precision", "-"))
        c2.metric("Accuracy", metrics.get("accuracy", "-"))
        st.caption(f"Trained on {metrics.get('n_train_rows', '?')} patients only. "
                   "Small dataset, so scores are an estimate.")
    st.caption("Data: UCI-based Heart Disease dataset (Kaggle, johnsmith88). "
               "Not representative of every population, including Pakistan.")

# ---------------- Input form ----------------
st.subheader("Patient details")

SEX = {"Female": 0, "Male": 1}
YESNO = {"No": 0, "Yes": 1}

with st.form("patient_form"):
    st.markdown("**Basic info**")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", 20, 100, 55)
    sex_label = c2.selectbox("Sex", list(SEX))

    st.markdown("**Measurements**")
    c1, c2 = st.columns(2)
    trestbps = c1.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
    chol = c2.number_input("Serum cholesterol (mg/dl)", 100, 600, 240)
    thalach = c1.number_input("Maximum heart rate achieved", 60, 220, 150)
    oldpeak = c2.number_input("ST depression after exercise (oldpeak)", 0.0, 7.0, 1.0, step=0.1)

    st.markdown("**Tests and symptoms** (codes exactly as in the dataset)")
    c1, c2 = st.columns(2)
    cp = c1.selectbox("Chest pain type (cp)", [0, 1, 2, 3])
    restecg = c2.selectbox("Resting ECG result (restecg)", [0, 1, 2])
    slope = c1.selectbox("Slope of peak-exercise ST segment (slope)", [0, 1, 2])
    thal = c2.selectbox("Thalassemia test code (thal)", [0, 1, 2, 3], index=2)
    ca = c1.selectbox("Major vessels coloured by fluoroscopy (ca)", [0, 1, 2, 3, 4])
    fbs_label = c2.selectbox("Fasting blood sugar above 120 mg/dl", list(YESNO))
    exang_label = c1.selectbox("Exercise-induced angina", list(YESNO))

    submitted = st.form_submit_button("Check risk", type="primary", use_container_width=True)

# ---------------- Prediction ----------------
if submitted:
    patient = {
        "age": age, "trestbps": trestbps, "chol": chol, "thalach": thalach, "oldpeak": oldpeak,
        "sex": SEX[sex_label], "cp": cp, "fbs": YESNO[fbs_label], "restecg": restecg,
        "exang": YESNO[exang_label], "slope": slope, "ca": ca, "thal": thal,
    }
    row = pd.DataFrame([patient])[features]          # same column order as training
    prob = float(model.predict_proba(row)[0, 1])
    flagged = prob >= threshold

    st.subheader("Result")
    if flagged:
        st.error(f"### Higher risk: please see a doctor\nEstimated probability: **{prob:.0%}**")
    else:
        st.success(f"### Lower risk\nEstimated probability: **{prob:.0%}**")

    st.progress(min(max(prob, 0.0), 1.0))
    st.caption(f"Flagged as higher risk when probability is at least {threshold:.0%}. "
               "A lower-risk result does not rule out heart disease.")

    # warn about values outside what the model saw in training
    odd = [f"{k} = {patient[k]} (training range {lo:g} to {hi:g})"
           for k, (lo, hi) in ranges.items() if not lo <= patient[k] <= hi]
    if odd:
        st.info("Some inputs are outside the range the model was trained on, so the estimate is less reliable:\n- "
                + "\n- ".join(odd))

    with st.expander("Values sent to the model"):
        st.dataframe(row.T.rename(columns={0: "value"}))
