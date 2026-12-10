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

st.set_page_config(page_title="Heart Disease Risk Screening", page_icon="❤️", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ink: #18364a;
        --muted: #62798a;
        --teal: #0f766e;
        --line: #e2eaf0;
        --surface: #ffffff;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 10% 0%, rgba(209, 239, 233, 0.58), transparent 34rem),
            #f4f7fa;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1180px;
        padding: 2rem 2.25rem 4rem;
    }
    html { scroll-behavior: smooth; }
    .site-header {
        position: sticky;
        top: 3.5rem;
        z-index: 30;
        display: grid;
        grid-template-columns: 1fr auto 1fr;
        align-items: center;
        gap: 1rem;
        margin: 0 0 1.2rem;
        padding: 0.7rem 0.9rem;
        border: 1px solid rgba(220, 231, 237, 0.9);
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.9);
        box-shadow: 0 8px 24px rgba(24, 54, 74, 0.07);
        backdrop-filter: blur(14px);
    }
    .site-brand {
        display: inline-flex;
        width: fit-content;
        align-items: center;
        gap: 0.65rem;
        color: var(--ink);
        text-decoration: none;
    }
    .site-brand-mark {
        display: grid;
        width: 2.55rem;
        height: 2.55rem;
        place-items: center;
        border-radius: 12px;
        background: linear-gradient(145deg, #12384d, #147d78);
        color: #fff;
        font-size: 1.1rem;
        font-weight: 800;
        letter-spacing: -0.06em;
    }
    .site-brand-copy { display: grid; gap: 0.08rem; }
    .site-brand-name {
        color: var(--ink);
        font-size: 0.97rem;
        font-weight: 780;
        letter-spacing: -0.025em;
        line-height: 1.1;
    }
    .site-brand-name span { color: var(--teal); }
    .site-brand-caption {
        color: var(--muted);
        font-size: 0.58rem;
        font-weight: 750;
        letter-spacing: 0.12em;
    }
    .site-nav {
        display: flex;
        align-items: center;
        gap: 0.25rem;
    }
    .site-nav a {
        padding: 0.6rem 0.8rem;
        border-radius: 9px;
        color: #526a7a;
        font-size: 0.84rem;
        font-weight: 650;
        text-decoration: none;
        transition: color 160ms ease, background 160ms ease;
    }
    .site-nav a:hover, .site-nav a:focus-visible {
        background: #eef6f4;
        color: var(--teal);
    }
    .site-cta {
        display: inline-flex;
        width: fit-content;
        align-items: center;
        justify-self: end;
        gap: 0.55rem;
        padding: 0.7rem 1rem;
        border: 1px solid #0f766e;
        border-radius: 10px;
        background: #0f766e;
        color: #fff !important;
        font-size: 0.82rem;
        font-weight: 700;
        text-decoration: none;
        transition: transform 160ms ease, box-shadow 160ms ease, background 160ms ease;
    }
    .site-cta:hover, .site-cta:focus-visible {
        transform: translateY(-1px);
        background: #105f5b;
        box-shadow: 0 7px 16px rgba(15, 118, 110, 0.2);
    }
    .site-cta:focus-visible, .site-brand:focus-visible {
        outline: 3px solid #83cfc1;
        outline-offset: 3px;
    }
    h1, h2, h3, label { color: var(--ink); }
    [data-testid="stCaptionContainer"], small { color: var(--muted); }

    .screening-hero {
        position: relative;
        overflow: hidden;
        margin: 0 0 2rem;
        padding: 2.7rem 3rem;
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 26px;
        background: linear-gradient(118deg, #102d43 0%, #125b64 65%, #147d78 100%);
        box-shadow: 0 22px 48px rgba(16, 45, 67, 0.17);
        color: #fff;
    }
    .screening-hero::before, .screening-hero::after {
        position: absolute;
        right: -3rem;
        width: 18rem;
        height: 18rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 50%;
        content: "";
        pointer-events: none;
    }
    .screening-hero::before {
        top: -10rem;
        box-shadow: 0 0 0 2rem rgba(255, 255, 255, 0.035),
                    0 0 0 4rem rgba(255, 255, 255, 0.025);
    }
    .screening-hero::after {
        top: 7rem;
        right: 7rem;
        width: 5rem;
        height: 5rem;
        border-color: rgba(169, 227, 218, 0.3);
    }
    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        margin: 0 0 1rem;
        color: #a9e3da;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }
    .hero-eyebrow::before {
        width: 0.48rem;
        height: 0.48rem;
        border-radius: 50%;
        background: #73d5be;
        box-shadow: 0 0 0 4px rgba(115, 213, 190, 0.15);
        content: "";
    }
    .screening-hero h1 {
        margin: 0;
        color: #fff;
        font-size: clamp(2.2rem, 5vw, 3.35rem);
        font-weight: 750;
        letter-spacing: -0.045em;
        line-height: 1.05;
    }
    .screening-hero p {
        max-width: 44rem;
        margin: 1rem 0 0;
        color: rgba(255, 255, 255, 0.84);
        font-size: 1.02rem;
        line-height: 1.7;
    }
    .hero-footnote {
        display: inline-flex;
        margin-top: 1.35rem;
        padding: 0.45rem 0.75rem;
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
        color: #d7f0eb;
        font-size: 0.76rem;
        font-weight: 650;
        letter-spacing: 0.04em;
    }
    .section-heading {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        margin: 1.9rem 0 0.3rem;
    }
    .section-heading .section-index {
        display: grid;
        width: 2.2rem;
        height: 2.2rem;
        flex: 0 0 auto;
        place-items: center;
        border: 1px solid #cfe7e2;
        border-radius: 10px;
        background: #eaf5f2;
        color: var(--teal);
        font-size: 0.78rem;
        font-weight: 750;
    }
    .section-heading h2 {
        margin: 0;
        font-size: 1.35rem;
        letter-spacing: -0.025em;
    }
    .section-heading p {
        margin: 0.22rem 0 0;
        color: var(--muted);
        font-size: 0.9rem;
    }
    [data-testid="stMetric"] {
        min-height: 7rem;
        padding: 1rem 1.15rem;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: var(--surface);
        box-shadow: 0 8px 22px rgba(24, 54, 74, 0.045);
    }
    [data-testid="stMetricLabel"] p {
        color: var(--muted);
        font-size: 0.82rem;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: var(--ink);
        font-size: 1.5rem;
        font-weight: 750;
    }
    [data-testid="stForm"] {
        padding: 0;
        border: 0;
        background: transparent;
        box-shadow: none;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        margin: 0.65rem 0 0.9rem;
        border: 1px solid var(--line);
        border-radius: 18px;
        background: var(--surface);
        box-shadow: 0 9px 24px rgba(24, 54, 74, 0.045);
    }
    .form-section-heading {
        display: flex;
        align-items: flex-start;
        gap: 0.8rem;
        margin: 0 0 1rem;
    }
    .form-section-heading .section-index {
        display: grid;
        width: 1.9rem;
        height: 1.9rem;
        flex: 0 0 auto;
        place-items: center;
        border-radius: 9px;
        background: #eaf5f2;
        color: var(--teal);
        font-size: 0.74rem;
        font-weight: 750;
    }
    .form-section-heading h3 {
        margin: 0;
        font-size: 1.05rem;
        font-weight: 700;
    }
    .form-section-heading p {
        margin: 0.18rem 0 0;
        color: var(--muted);
        font-size: 0.84rem;
    }
    [data-testid="stNumberInput"] input {
        border: 1px solid #d6e1e8;
        border-radius: 10px;
        background: #fff;
        color: var(--ink);
        transition: border-color 160ms ease, box-shadow 160ms ease;
    }
    [data-testid="stNumberInput"]:focus-within,
    [data-testid="stSelectbox"]:focus-within {
        border-color: var(--teal);
        box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.12);
    }
    [data-testid="stFormSubmitButton"] button {
        min-height: 3.2rem;
        border: 0;
        border-radius: 11px;
        background: linear-gradient(105deg, #117c73, #12676c);
        box-shadow: 0 8px 18px rgba(15, 118, 110, 0.2);
        font-weight: 700;
        transition: transform 160ms ease, box-shadow 160ms ease, filter 160ms ease;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-2px);
        box-shadow: 0 11px 22px rgba(15, 118, 110, 0.25);
        filter: brightness(1.04);
    }
    [data-testid="stFormSubmitButton"] button:focus-visible {
        outline: 3px solid #8bd1c7;
        outline-offset: 3px;
    }
    [data-testid="stAlert"] {
        border-radius: 14px;
        box-shadow: 0 8px 22px rgba(24, 54, 74, 0.05);
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid var(--line);
        background: #f9fbfc;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        line-height: 1.6;
    }
    div[role="dialog"] {
        border-radius: 24px;
        background: #fff;
        box-shadow: 0 28px 80px rgba(13, 35, 51, 0.28);
    }
    .result-panel {
        overflow: hidden;
        border: 1px solid #e2eaf0;
        border-radius: 20px;
        background: linear-gradient(180deg, #fff 0%, #f9fbfc 100%);
        box-shadow: 0 12px 30px rgba(24, 54, 74, 0.07);
    }
    .result-panel__header {
        display: flex;
        align-items: flex-start;
        gap: 1rem;
        padding: 1.5rem 1.6rem 1.3rem;
    }
    .result-panel--higher .result-panel__header {
        background: linear-gradient(120deg, #fff5f4, #fff 78%);
    }
    .result-panel--lower .result-panel__header {
        background: linear-gradient(120deg, #eef9f5, #fff 78%);
    }
    .result-icon {
        display: grid;
        width: 3rem;
        height: 3rem;
        flex: 0 0 auto;
        place-items: center;
        border-radius: 14px;
        font-size: 1.35rem;
        font-weight: 800;
    }
    .result-panel--higher .result-icon {
        background: #fde4e2;
        color: #b83c40;
    }
    .result-panel--lower .result-icon {
        background: #dff3ea;
        color: #16735f;
    }
    .result-kicker {
        margin: 0 0 0.35rem;
        color: var(--muted);
        font-size: 0.7rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .result-panel h2 {
        margin: 0;
        color: var(--ink);
        font-size: 1.45rem;
        letter-spacing: -0.025em;
    }
    .result-summary {
        margin: 0.45rem 0 0;
        color: #526a7a;
        font-size: 0.9rem;
        line-height: 1.55;
    }
    .result-panel__body { padding: 1.35rem 1.6rem 1.55rem; }
    .result-score-row {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: 0.8rem;
    }
    .result-score-label {
        color: var(--muted);
        font-size: 0.85rem;
        font-weight: 600;
    }
    .result-score {
        margin-top: 0.15rem;
        color: var(--ink);
        font-size: 2.7rem;
        font-weight: 780;
        letter-spacing: -0.06em;
        line-height: 1;
    }
    .result-threshold-pill {
        padding: 0.48rem 0.7rem;
        border: 1px solid #dfe8ed;
        border-radius: 999px;
        background: #f5f8fa;
        color: #486273;
        font-size: 0.75rem;
        font-weight: 650;
        white-space: nowrap;
    }
    .result-meter {
        position: relative;
        height: 0.7rem;
        overflow: hidden;
        border-radius: 999px;
        background: #e8eef2;
    }
    .result-meter__fill {
        height: 100%;
        border-radius: inherit;
        transition: width 550ms ease;
    }
    .result-panel--higher .result-meter__fill {
        background: linear-gradient(90deg, #e98676, #c94d51);
    }
    .result-panel--lower .result-meter__fill {
        background: linear-gradient(90deg, #55b99a, #168373);
    }
    .result-meter__marker {
        position: absolute;
        top: -0.1rem;
        width: 2px;
        height: 0.9rem;
        background: #19374b;
        box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.85);
    }
    .result-meter-legend {
        display: flex;
        justify-content: space-between;
        gap: 0.5rem;
        margin-top: 0.45rem;
        color: var(--muted);
        font-size: 0.72rem;
    }
    .result-disclaimer {
        margin-top: 1.25rem;
        padding: 0.85rem 1rem;
        border: 1px solid #e4ebf0;
        border-radius: 12px;
        background: #f5f8fa;
        color: #526a7a;
        font-size: 0.8rem;
        line-height: 1.5;
    }
    .result-disclaimer strong {
        display: block;
        margin-bottom: 0.15rem;
        color: var(--ink);
        font-size: 0.82rem;
    }
    @media (max-width: 640px) {
        .block-container { padding: 1rem 1rem 2.5rem; }
        .site-header {
            grid-template-columns: 1fr auto;
            gap: 0.6rem;
            padding: 0.6rem;
        }
        .site-nav { display: none; }
        .site-cta { padding: 0.62rem 0.7rem; font-size: 0.74rem; }
        .screening-hero { padding: 1.8rem 1.45rem; border-radius: 20px; }
        .screening-hero::after { right: 2rem; }
        [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
        .result-panel__header, .result-panel__body { padding: 1.1rem; }
        .result-score { font-size: 2.25rem; }
        .result-threshold-pill { font-size: 0.68rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            scroll-behavior: auto !important;
            transition: none !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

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
st.markdown(
    """
    <header class="site-header" aria-label="Main site header">
        <a class="site-brand" href="#page-top" aria-label="CardioScreen home">
            <span class="site-brand-mark" aria-hidden="true">C</span>
            <span class="site-brand-copy">
                <span class="site-brand-name">Cardio<span>Screen</span></span>
                <span class="site-brand-caption">EDUCATIONAL ML DEMO</span>
            </span>
        </a>
        <nav class="site-nav" aria-label="Main navigation">
            <a href="#model-snapshot">Model overview</a>
            <a href="#patient-assessment">Assessment</a>
        </nav>
        <a class="site-cta" href="#patient-assessment">
            Start assessment <span aria-hidden="true">→</span>
        </a>
    </header>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="screening-hero" id="page-top">
        <p class="hero-eyebrow">Cardiovascular health · Machine learning demo</p>
        <h1>Heart Disease Risk Screening</h1>
        <p>A clear, data-informed screening experience. Enter patient measurements to see how
        a Logistic Regression model estimates heart disease risk.</p>
        <span class="hero-footnote">Educational project · Not a medical diagnosis</span>
    </section>
    """,
    unsafe_allow_html=True,
)

# ---------------- Model snapshot ----------------
st.markdown(
    """
    <div class="section-heading" id="model-snapshot">
        <span class="section-index">01</span>
        <div><h2>Model snapshot</h2><p>Transparent evaluation metrics from the held-out test set</p></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if metrics:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", metrics.get("roc_auc", "—"), help="How well the model separates the two classes.")
    c2.metric("Recall", metrics.get("recall", "—"), help="Share of positive cases identified in the test set.")
    c3.metric("Precision", metrics.get("precision", "—"), help="Share of positive predictions that were correct in the test set.")
    c4.metric("Accuracy", metrics.get("accuracy", "—"), help="Share of test-set predictions that were correct.")
    st.caption(
        f"{bundle.get('model_name', 'Model')} · trained on "
        f"{metrics.get('n_train_rows', '?')} records. Dataset metrics are estimates, "
        "not clinical validation."
    )
else:
    st.info(f"Screening model: {bundle.get('model_name', 'Unknown')}")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("About this demo")
    st.write(f"**Model:** {bundle.get('model_name', 'Unknown')}")
    st.write(f"**Inputs:** {len(features)} patient measurements")
    st.metric("Decision threshold", f"{threshold:.0%}")
    st.caption(
        "The threshold is set below 50% to prioritize finding more positive cases, "
        "with the trade-off of more false alarms."
    )
    st.divider()
    st.subheader("Important limitations")
    st.caption(
        "This is an educational prototype trained on a small, UCI-based dataset. "
        "It is not a medical device, diagnosis, or substitute for professional care."
    )
    st.caption("Dataset source: UCI-based Heart Disease dataset (Kaggle, johnsmith88).")

# ---------------- Input form ----------------
st.markdown(
    """
    <div class="section-heading" id="patient-assessment">
        <span class="section-index">02</span>
        <div><h2>Patient assessment</h2>
        <p>Complete each section, then generate an estimate. Fields marked with units expect the values shown.</p></div>
    </div>
    """,
    unsafe_allow_html=True,
)

SEX = {"Female": 0, "Male": 1}
YESNO = {"No": 0, "Yes": 1}

with st.form("patient_form"):
    with st.container(border=True):
        st.markdown(
            """
            <div class="form-section-heading">
                <span class="section-index">01</span>
                <div><h3>Patient profile</h3><p>Basic demographic information</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        age = c1.number_input("Age (years)", 20, 100, 55, help="Enter an age between 20 and 100.")
        sex_label = c2.selectbox(
            "Sex", list(SEX), help="This field is mapped to the encoding used by the source dataset."
        )

    with st.container(border=True):
        st.markdown(
            """
            <div class="form-section-heading">
                <span class="section-index">02</span>
                <div><h3>Clinical measurements</h3><p>Enter the recorded values in the units shown</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        trestbps = c1.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
        chol = c2.number_input("Serum cholesterol (mg/dl)", 100, 600, 240)
        thalach = c1.number_input("Maximum heart rate achieved", 60, 220, 150)
        oldpeak = c2.number_input(
            "ST depression after exercise (oldpeak)", 0.0, 7.0, 1.0, step=0.1
        )

    with st.container(border=True):
        st.markdown(
            """
            <div class="form-section-heading">
                <span class="section-index">03</span>
                <div><h3>Tests and symptoms</h3>
                <p>Categorical options use the numeric codes from the source dataset.</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        cp = c1.selectbox(
            "Chest pain type (cp)", [0, 1, 2, 3],
            help="Dataset category code; select the recorded value (0–3).",
        )
        restecg = c2.selectbox(
            "Resting ECG result (restecg)", [0, 1, 2],
            help="Dataset category code; select the recorded value (0–2).",
        )
        slope = c1.selectbox(
            "Slope of peak-exercise ST segment (slope)", [0, 1, 2],
            help="Dataset category code; select the recorded value (0–2).",
        )
        thal = c2.selectbox(
            "Thalassemia test code (thal)", [0, 1, 2, 3], index=2,
            help="Dataset category code; select the recorded value (0–3).",
        )
        ca = c1.selectbox(
            "Major vessels coloured by fluoroscopy (ca)", [0, 1, 2, 3, 4],
            help="Dataset category code; select the recorded value (0–4).",
        )
        fbs_label = c2.selectbox(
            "Fasting blood sugar above 120 mg/dl", list(YESNO)
        )
        exang_label = c1.selectbox("Exercise-induced angina", list(YESNO))

    submitted = st.form_submit_button(
        "Generate screening estimate", type="primary", use_container_width=True
    )

# ---------------- Prediction result dialog ----------------
@st.dialog("Your screening estimate", width="large")
def show_screening_result(prob, flagged, threshold, out_of_range, row):
    probability_pct = min(max(prob, 0.0), 1.0) * 100
    threshold_pct = min(max(threshold, 0.0), 1.0) * 100

    if flagged:
        state_class = "higher"
        symbol = "!"
        status = "Higher model estimate"
        summary = (
            "This estimate is at or above the project's screening threshold. "
            "Consider discussing your results with a healthcare professional."
        )
    else:
        state_class = "lower"
        symbol = "i"
        status = "Lower model estimate"
        summary = (
            "This estimate is below the project's screening threshold. "
            "A lower estimate does not rule out heart disease."
        )

    st.markdown(
        f"""
        <div class="result-panel result-panel--{state_class}">
            <div class="result-panel__header">
                <div class="result-icon">{symbol}</div>
                <div>
                    <p class="result-kicker">Model screening output</p>
                    <h2>{status}</h2>
                    <p class="result-summary">{summary}</p>
                </div>
            </div>
            <div class="result-panel__body">
                <div class="result-score-row">
                    <div>
                        <div class="result-score-label">Estimated probability</div>
                        <div class="result-score">{prob:.0%}</div>
                    </div>
                    <span class="result-threshold-pill">Decision threshold: {threshold:.0%}</span>
                </div>
                <div class="result-meter" role="meter" aria-label="Estimated probability"
                     aria-valuemin="0" aria-valuemax="100" aria-valuenow="{probability_pct:.0f}">
                    <div class="result-meter__fill" style="width: {probability_pct:.2f}%"></div>
                    <i class="result-meter__marker" style="left: {threshold_pct:.2f}%"></i>
                </div>
                <div class="result-meter-legend">
                    <span>0%</span><span>Marker shows the decision threshold</span><span>100%</span>
                </div>
                <div class="result-disclaimer">
                    <strong>Important</strong>
                    This educational model is not a medical device or diagnosis. Always consult a
                    qualified healthcare professional about health concerns.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if out_of_range:
        st.warning(
            "Some inputs are outside the range seen during training, so this estimate may be "
            "less reliable:\n\n- " + "\n- ".join(out_of_range)
        )

    with st.expander("Review values sent to the model"):
        st.dataframe(row.T.rename(columns={0: "value"}))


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

    # warn about values outside what the model saw in training
    odd = [f"{k} = {patient[k]} (training range {lo:g} to {hi:g})"
           for k, (lo, hi) in ranges.items() if not lo <= patient[k] <= hi]
    show_screening_result(prob, flagged, threshold, odd, row)
