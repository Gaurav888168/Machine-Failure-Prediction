"""Interactive Streamlit demo for machine failure prediction."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "ai4i+2020+predictive+maintenance+dataset"
    / "ai4i2020.csv"
)
MODEL_PATH = PROJECT_ROOT / "models" / "machine_failure_model.joblib"
TARGET_COLUMN = "Machine failure"

st.set_page_config(
    page_title="Machine Failure Prediction",
    page_icon="⚙️",
    layout="wide",
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


st.title("Machine Failure Prediction")
st.markdown("**Industrial AI · Sensor Data · Predictive Maintenance**")
st.write(
    "Explore the benchmark dataset and estimate machine failure risk from "
    "operating conditions."
)

if not DATA_PATH.is_file():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

if not MODEL_PATH.is_file():
    st.error(f"Trained model not found: {MODEL_PATH}. Run `python train_model.py` first.")
    st.stop()

dataset = load_dataset()
model_bundle = load_model()
model = model_bundle["model"]

failure_count = int(dataset[TARGET_COLUMN].sum())
failure_rate = float(dataset[TARGET_COLUMN].mean())

summary_columns = st.columns(3)
summary_columns[0].metric("Dataset records", f"{len(dataset):,}")
summary_columns[1].metric("Recorded failures", f"{failure_count:,}")
summary_columns[2].metric("Failure rate", f"{failure_rate:.1%}")

st.divider()
input_column, overview_column = st.columns([1, 1])

with input_column:
    st.subheader("Try a sensor reading")
    st.caption("Adjust the values, then assess the model's prediction.")

    with st.form("prediction_form"):
        product_type = st.selectbox("Product type", ["L", "M", "H"], index=1)
        first_row, second_row = st.columns(2)
        with first_row:
            air_temperature = st.number_input(
                "Air temperature (K)", min_value=250.0, max_value=350.0,
                value=298.1, step=0.1,
            )
            rotational_speed = st.number_input(
                "Rotational speed (rpm)", min_value=500, max_value=5000,
                value=1551, step=10,
            )
            tool_wear = st.number_input(
                "Tool wear (min)", min_value=0, max_value=300, value=0, step=1,
            )
        with second_row:
            process_temperature = st.number_input(
                "Process temperature (K)", min_value=250.0, max_value=400.0,
                value=308.6, step=0.1,
            )
            torque = st.number_input(
                "Torque (Nm)", min_value=0.0, max_value=100.0,
                value=42.8, step=0.1,
            )

        submitted = st.form_submit_button(
            "Assess failure risk",
            type="primary",
            width="stretch",
        )

    if submitted:
        reading = pd.DataFrame(
            [
                {
                    "Type": product_type,
                    "Air temperature [K]": air_temperature,
                    "Process temperature [K]": process_temperature,
                    "Rotational speed [rpm]": rotational_speed,
                    "Torque [Nm]": torque,
                    "Tool wear [min]": tool_wear,
                }
            ],
            columns=model_bundle["feature_columns"],
        )
        failure_class_index = list(model.classes_).index(1)
        failure_probability = float(model.predict_proba(reading)[0][failure_class_index])
        prediction = int(model.predict(reading)[0])

        st.metric("Model-estimated failure probability", f"{failure_probability:.1%}")
        st.progress(failure_probability)
        if prediction == 1:
            st.error("Prediction: potential machine failure")
        else:
            st.success("Prediction: no failure detected")

with overview_column:
    st.subheader("Dataset overview")
    st.caption("AI4I 2020 Predictive Maintenance dataset")
    st.bar_chart(
        dataset[TARGET_COLUMN].value_counts().rename(
            index={0: "No failure", 1: "Failure"}
        )
    )
    with st.expander("Preview sample records"):
        st.dataframe(dataset.head(10), width="stretch", hide_index=True)

st.divider()
st.caption(
    "Demo only — this benchmark model is not validated for operational or safety-critical use."
)
