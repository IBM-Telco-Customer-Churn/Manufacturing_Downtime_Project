from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Machine Fault Detection", page_icon="⚙️", layout="wide")

FEATURES = [
    "hydraulic_pressure", "coolant_pressure", "air_system_pressure",
    "coolant_temperature", "hydraulic_oil_temperature",
    "spindle_bearing_temperature", "spindle_vibration", "tool_vibration",
    "spindle_speed", "voltage", "torque", "cutting",
]
TARGET = "downtime_flag"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "manufacturing_cleaned_filled.csv"

st.markdown("""
<style>
    .stApp { background: #f5f7fb; color: #102a43; }
    [data-testid="stMetric"] {
        background: #ffffff;
        padding: 16px 18px;
        border: 1px solid #e4eaf2;
        border-radius: 12px;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: #102a43 !important;
    }
    .stMarkdown, .stMarkdown p, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
    [data-testid="stCaptionContainer"],
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p {
        color: #102a43 !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: #334e68;
    }
    .stTabs [aria-selected="true"] {
        color: #176b87 !important;
    }
    [data-testid="stSidebar"] {
        background-color: #16191f !important;
    }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f0f4f8 !important;
    }
    .hero {
        padding: 28px 30px;
        border-radius: 18px;
        color: #ffffff;
        background: linear-gradient(115deg,#102a43,#176b87);
        margin-bottom: 20px;
    }
    .hero h1 { margin: 0 0 6px 0; font-size: 2rem; color: #ffffff !important; }
    .hero p { margin: 0; color: #d9edf5 !important; }
    .hint { color: #486581 !important; font-size: .9rem; }
</style>
<div class="hero"><h1>⚙️ Machine Fault Detection</h1><p>Predict downtime risk from live machine sensor readings with a K-Nearest Neighbors classifier.</p></div>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes | None, path_text: str) -> pd.DataFrame:
    if file_bytes is not None:
        return pd.read_csv(BytesIO(file_bytes))
    return pd.read_csv(path_text)


@st.cache_resource(show_spinner="Preparing the KNN model…")
def train_model(csv_bytes: bytes | None, path_text: str):
    df = load_data(csv_bytes, path_text)
    missing = [column for column in FEATURES + [TARGET] if column not in df.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    X, y = df[FEATURES].copy(), df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    evaluation = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier()),
    ])
    evaluation.fit(X_train, y_train)
    predicted = evaluation.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predicted, labels=[0, 1], zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "failure_precision": precision[1],
        "failure_recall": recall[1],
        "failure_f1": f1[1],
        "matrix": confusion_matrix(y_test, predicted, labels=[0, 1]),
        "test_rows": len(y_test),
    }
    deployed = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier()),
    ]).fit(X, y)
    return df, deployed, metrics


with st.sidebar:
    st.header("Data source")
    uploaded = st.file_uploader(
        "Upload labeled training data (CSV)",
        type="csv",
        help="Must include the 12 sensor features and downtime_flag.",
    )
    if uploaded:
        data_bytes = uploaded.getvalue()
        source_label = uploaded.name
    elif DATA_PATH.exists():
        data_bytes = None
        source_label = DATA_PATH.name
    else:
        data_bytes = None
        source_label = ""
    st.caption("Expected columns: 12 sensor readings and downtime_flag for training.")

if not source_label:
    st.error("Ensure data/processed/manufacturing_cleaned_filled.csv exists, or upload a labeled CSV in the sidebar.")
    st.stop()

try:
    df, model, metrics = train_model(data_bytes, str(DATA_PATH))
except Exception as exc:
    st.error(f"Could not prepare the model: {exc}")
    st.stop()

st.caption(f"Training data: **{source_label}** · {len(df):,} rows · 12 sensor features · 75/25 stratified evaluation")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Holdout accuracy", f"{metrics['accuracy']:.1%}")
m2.metric("Failure recall", f"{metrics['failure_recall']:.1%}", help="Share of actual failures detected in the holdout set.")
m3.metric("Failure precision", f"{metrics['failure_precision']:.1%}", help="Share of predicted failures that were actual failures.")
m4.metric("Failure F1", f"{metrics['failure_f1']:.1%}")

single_tab, batch_tab, model_tab = st.tabs(["Single prediction", "Batch predictions", "Model details"])

with single_tab:
    st.subheader("Enter current sensor readings")
    st.markdown('<p class="hint">Values are prefilled with the dataset median. Edit readings to assess a machine state.</p>', unsafe_allow_html=True)
    medians = df[FEATURES].median(numeric_only=True)
    left, right = st.columns(2)
    input_values = {}
    for index, feature in enumerate(FEATURES):
        series = pd.to_numeric(df[feature], errors="coerce").dropna()
        low, high = float(series.min()), float(series.max())
        default = float(medians[feature])
        if low == high:
            low, high = default - 1.0, default + 1.0
        step = max((high - low) / 100, 0.001)
        with (left if index % 2 == 0 else right):
            input_values[feature] = st.number_input(
                feature.replace("_", " ").title(),
                min_value=low,
                max_value=high,
                value=min(max(default, low), high),
                step=step,
                format="%.3f",
                key=f"single_{feature}",
            )
    if st.button("Analyze machine", type="primary", width="stretch"):
        sample = pd.DataFrame([input_values], columns=FEATURES)
        prediction = int(model.predict(sample)[0])
        probability = float(model.predict_proba(sample)[0][1])
        st.progress(probability, text=f"Estimated failure probability: {probability:.1%}")
        if prediction == 1:
            st.error("⚠️ **Fault risk detected** — this sensor profile is classified as a machine failure.")
        else:
            st.success("✅ **No fault detected** — this sensor profile is classified as normal operation.")

with batch_tab:
    st.subheader("Score a batch of machines")
    batch_file = st.file_uploader("Upload sensor readings CSV", type="csv", key="batch", help="A downtime_flag column is not required.")
    if batch_file:
        try:
            batch = pd.read_csv(batch_file)
            absent = [name for name in FEATURES if name not in batch.columns]
            if absent:
                st.error("Missing sensor columns: " + ", ".join(absent))
            else:
                scored = batch.copy()
                scored["fault_prediction"] = model.predict(batch[FEATURES]).astype(int)
                scored["fault_probability"] = model.predict_proba(batch[FEATURES])[:, 1]
                scored["status"] = scored["fault_prediction"].map({0: "Normal", 1: "Fault risk"})
                st.dataframe(scored, width="stretch", hide_index=True)
                st.download_button(
                    "Download predictions CSV",
                    scored.to_csv(index=False).encode("utf-8"),
                    "fault_predictions.csv",
                    "text/csv",
                    type="primary",
                )
        except Exception as exc:
            st.error(f"Unable to score this file: {exc}")
    else:
        st.info("Upload a CSV with the 12 sensor feature columns listed in the Model details tab.")

with model_tab:
    st.subheader("KNN model and evaluation")
    st.write("The page evaluates the project’s default KNN pipeline on a stratified 25% holdout, then refits the deployable model on all labeled rows.")
    st.write("**Preprocessing:** median imputation → standard scaling → K-Nearest Neighbors (default settings).")
    st.write("**Target:** `downtime_flag` (0 = normal, 1 = machine failure).")
    st.write("**Evaluation split:** 75/25, stratified, random state 42.")
    st.write("**Sensor features:** " + ", ".join(FEATURES))
    tn, fp, fn, tp = metrics["matrix"].ravel()
    st.dataframe(
        pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["Actual normal", "Actual failure"],
            columns=["Predicted normal", "Predicted failure"],
        ),
        width="stretch",
    )
    st.caption(f"Holdout test rows: {metrics['test_rows']:,}. Scores are evaluation results from this dataset; check failure recall when assessing missed-fault risk.")